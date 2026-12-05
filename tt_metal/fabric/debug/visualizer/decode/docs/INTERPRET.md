# Interpretation

How decode turns a typed value into what a person reads, and how a region's values become its `decoded` in the
decoded file. This is boundary 4 in decode's [README](../README.md), and the region shapes the router stage (boundary
5) writes with it.

```mermaid
flowchart LR
    values(["RegionValues#lt;T#gt;"]) --> region_json["make_decoded_region_json"]
    region_json -- "each element<br/>+ ValueContext" --> interpreter["Interpreter#lt;T#gt;"]
    interpreter -- "JSON" --> region_json
    region_json --> decoded(["the region's decoded"])
```

## Interpreters

### The contract

Each type the manifest registers has an `Interpreter<T>` specialization, with one of:

```cpp
// One element of a region.
static json make_json(const T& value, const ValueContext& context);
// The whole region at once, for a type that means nothing one element at a time (std::byte).
static json make_region_json(std::span<const T> elements, const ValueContext& context);
```

An interpreter:

- sees one value, already its type. It never sees bytes, another region, another round or another router. Anything
that needs two values is analysis (see [ANALYSES.md](ANALYSES.md));
- never throws, whatever the value holds. A value no enumerator names, or a telemetry block of another version, is
shown as what it is;
- names each member it shows. A member added to a struct is left out until it's added to the interpreter, and one
renamed or removed fails to build.

A `static_assert` at the end of `fabric_decode_interpret.hpp` checks that every type in the manifest's
`RegisteredTypes` has an interpreter, the packet header types included. A type added to the model fails to build until
decode can show it.

### The context

Most interpreters need only their value. The few that need more read it from the value's `ValueContext`, which the
router stage builds as it walks, so building one looks nothing up:

```mermaid
flowchart LR
    rank(["RankContext<br/>facts, MeshGeometry<br/>once per rank"]) --> context
    router(["mesh, router, router_ref<br/>once per router"]) --> context
    region(["path<br/>once per region"]) --> context
    element(["element_index<br/>once per element"]) --> context(["ValueContext"])
```

| Member | What reads it |
| --- | --- |
| `rank.facts` | The NOC address layout for a packet's command, the telemetry version, whether the fabric is 2D |
| `rank.geometry` | A packet's path (see [PACKET_PATH.md](PACKET_PATH.md)) |
| `mesh` | A 2D route's maps, whose lengths are the mesh's rows and columns |
| `router`, `router_ref` | Each ERISC's telemetry and profiling fields, and where a packet's path starts |
| `path` | Which ERISC or channel the value is in, read with the manifest's path accessors (`find_region_path_erisc`, `find_region_path_channel`) |
| `element_index` | Which element of the region the value is, such as a code profiling timer's bit |

### What each interpreter shows

| Type | Shown as |
| --- | --- |
| `uint32_t` | The number |
| `std::byte` | The whole region: `size_bytes` and `nonzero_bytes` |
| An enum (`EDMStatus`, `TerminationSignal`, `ConnectionValue`, `CoordinatedEriscContextSwitchState`) | `{ value, name }`, with `name` null when no enumerator has the value |
| A struct (`handshake_info_t`, `SenderChannelProducerCursor`, `EDMChannelWorkerLocationInfo`, `ChannelTrimmingOverrides`) | Its members by name. A handshake also says whether it's `complete` |
| `CodeProfilingTimerResult` | Element `i` is timer bit `i`: the timer's name, its counts, and whether the ERISC its path names enables it |
| `FabricTelemetry` | Its static and dynamic info, with null for each statistic the router's ERISCs don't write. A block of another version than this build's is shown as its version and raw words |
| `routing_l1_info_t` | Only `state_manager`, the router's own part. The rest is the chip's, written once per chip by the routing table analysis |
| A packet header | Null for a slot never written. Otherwise its members, its command, its route and its path (see [PACKET_PATH.md](PACKET_PATH.md)) |

Enum names come from `find_enum_name`, which uses enchantum. Enchantum finds enumerators by searching a range of
values, and `EDMStatus`'s and `EriscSyncStep`'s are outside it, so their names are listed in
`fabric_decode_enum_names.hpp`. Every name is written in lower case.

### Meaning analysis shares

Some meaning is needed by analysis as well as by the JSON, such as whether a handshake completed, or whether an ERISC
writes a telemetry statistic. It's written once as a named function returning a typed result
(`is_handshake_complete`, `writes_telemetry_statistic`, `find_enum_name`). The interpreter and the analysis both call
it, and analysis never reads JSON.

## A region's decoded

`make_decoded_region_json` puts a region's values into its `decoded`. The shape is picked from the manifest, never
from the data, so every router's same region has the same shape:

| Region | `decoded` |
| --- | --- |
| L1, one element | `{ at, value }` |
| L1, several elements | `{ at, elements: [...] }` |
| L1 of `std::byte` | `{ at, size_bytes, nonzero_bytes }` |
| Stream register | `{ at, raw, ... }`: `raw` is the whole word, then the value under `read_mask`, by its role (below) |
| Multi-sampled | Its shape above for the full read, and `rounds: [{ round, t_ns, value or elements }]` |
| Inactive | `{ active: false, at, size_bytes, nonzero_bytes }`, or for a stream register `{ active: false, at, raw }` |
| Unread | `{ unread: "<code>" }` |

`at` is where the full read's bytes of the region start in the `.bin`, so a person can find the raw bytes. A
multi-sampled region the full read didn't reach has only its `rounds`.

## Stream registers

A stream register holds a count or a scratch value. What a count means depends on the channel it's about, so its
`decoded` is read against facts from the manifest.

### The facts, from where the register sits

`describe_stream_register_facts(facts, router, path)` reads the register's path to find the channel or edge it
belongs to, and takes the facts from the model:

| Where | `depth` | `first_level_ack` |
| --- | --- | --- |
| A sender channel's fields | The channel's slots | Null |
| A receiver channel's fields | The channel's slots | Whether the ERISC in the path takes the VC's packets at first-level ack |
| A downstream edge's fields | The slots of the sibling's sender channel the edge lands on. Null when it lands on the tensix mux | Null |
| The router's own fields | Null | Null |

### What each role shows

| Role | Beside `count` and `depth` |
| --- | --- |
| `sender_free_slots`, `vc2_sender_free_slots` | `unsent`: `depth - count`, the channel's packets not sent yet |
| `downstream_free_slots` | `uncredited`: `depth - count`, the edge's slots in the sibling not credited back yet |
| `receiver_pkts_sent` | `taken_at`: `first_level_ack` or `retire`, when the ERISC takes the count |
| Any other count role | Nothing more |
| The ERISC sync (`multi_risc_teardown_sync`) | `value`, and the `phase` and `step` it says |
| Any other scratch register | Its type's interpreter's `value` |

A count above its depth can't be right: it was taken below zero, or given more than the channel holds. It's shown
with `signed`, the count sign-extended from the hardware count's width, and the derived value is null. The router
stage adds a `stream_count_out_of_range` finding for it.

## Adding a type

1. Register the type in the manifest's model, so a member can hold it (see the manifest's
[TYPE_REGISTRY.md](../../manifest/docs/TYPE_REGISTRY.md)). The build now fails here until it has an interpreter.
2. Specialize `Interpreter<T>` in `fabric_decode_interpret.hpp`, or beside its meaning when it has a file of its own,
like the packet headers'.
3. If analysis needs the same meaning, write it as a named function, and call it from both.
4. Add a test in `test_decode_interpret.cpp` when the interpreter reads its context.
