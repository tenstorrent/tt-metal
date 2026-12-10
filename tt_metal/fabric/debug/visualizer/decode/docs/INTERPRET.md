# Interpretation

How decode turns a typed value into what a person reads, and how a region's values become its `decoded` in the
decoded file. This is boundary 4 in decode's [README](../README.md), and the region shapes the router stage (boundary
5) writes with it.

```mermaid
flowchart LR
    values(["RegionValues#lt;T#gt;"]) --> region_json["make_decoded_region_json"]
    region_json -- "each element<br/>+ ValueContext" --> shown["make_shown"]
    shown -- "the T, or its<br/>Interpreter's Output" --> write_json["write_json"]
    write_json --> region_json
    region_json --> decoded(["the region's decoded"])
```

## How a value is shown

### The contract

A value is written by the visualizer's serializer, as any type the visualizer writes is (see the common
[SERIALIZE.md](../../common/docs/SERIALIZE.md)):

| `T` | JSON |
| --- | --- |
| An enum | Its enumerator's name in lower case, or its number as text when no enumerator has the value |
| An integer | The number |
| A `std::array` | A list, each element by its own type's rule |
| A struct reflection can read | An object of every member by its name, padding included, each by its own type's rule |

The keys are the device struct's member names: a member added to a kernel struct appears in the decoded file, and a
renamed one changes its key.

A kernel type whose meaning is more than its members, or that reflection can't read (a union, a struct with
constructors, a struct with a C array member), has a write-only `Serializer` in `fabric_decode_interpret.hpp`: a wire
type that holds its meaning. Being a serializer, it applies wherever its type appears, inside another kernel struct
too. Each is for a type only decode writes: the manifest holds device types only inside an `L1At` or `StreamReg`,
which never write a value.

A meaning that needs where the value is, its `ValueContext`, can't be a serializer, since `write_json` sees only the
value. Such a type specializes `Interpreter<T>` with an `Output`, a struct or a variant of structs the serializer
writes, and one of:

```cpp
using Output = ...;
// One element of a region.
static Output interpret(const T& value, const ValueContext& context);
// The whole region at once, for a type that means nothing one element at a time (std::byte).
static Output interpret_region(std::span<const T> elements, const ValueContext& context);
```

`shown_t<T>` is what one element is shown as: its `Interpreter`'s `Output`, or `T` itself. `make_shown(value,
context)` makes it, and `make_interpreted_json(value, context)` writes it.

### Described from the types

`describe_interpreted<T>()` describes what a `T` is shown as, from the type alone: `describe<shown_t<T>>()`, or a region
interpreter's `Output`, by the serializer's `describe` (see the common [DESCRIBE.md](../../common/docs/DESCRIBE.md)).
Nothing is described by hand. `EveryRegisteredTypeIsShownAsDescribed` shows each registered type and checks the JSON
against its description.

An interpreter, and a kernel type's `Serializer`:

- sees one value, already its type. It never sees bytes, another region, another round or another router. Anything
that needs two values is analysis (see [ANALYSES.md](ANALYSES.md));
- never throws, whatever the value holds. A value no enumerator names, or a telemetry block of another version, is
shown as what it is.

A `static_assert` at the end of `fabric_decode_interpret.hpp` checks that every type in the manifest's
`RegisteredTypes` has a serializer rule or an `Interpreter`, the packet header types included. A struct with a member
no rule writes, such as a float, fails where it's written.

### The context

Most values need nothing but themselves. The few interpreters that need more read it from the value's `ValueContext`,
which the router stage builds as it walks, so building one looks nothing up:

```mermaid
flowchart LR
    rank(["RankContext<br/>facts, MeshGeometry<br/>once per rank"]) --> context
    router(["mesh<br/>once per router"]) --> context
    region(["path<br/>once per region"]) --> context
    element(["element_index<br/>once per element"]) --> context(["ValueContext"])
```

| Member | What reads it |
| --- | --- |
| `rank.facts` | The NOC address layout for a packet's command, the telemetry version, whether the fabric is 2D |
| `mesh` | A 2D route's maps, whose lengths are the mesh's rows and columns |
| `path` | Which ERISC or channel the value is in, read with the manifest's path accessors (`find_region_path_erisc`, `find_region_path_channel`) |
| `element_index` | Which element of the region the value is, such as a code profiling timer's bit |

### What each type is shown as

| Type | Shown as |
| --- | --- |
| `uint32_t`, the enums, `SenderChannelProducerCursor`, `EDMChannelWorkerLocationInfo`, `ChannelTrimmingOverrides` | As the serializer writes them |
| `WorkerXY` | Serializer: `WorkerCoordinates`, `{ x, y }`. It has constructors, so reflection can't read its members |
| `RiscTimestampV2` | Serializer: the whole 64-bit word. It's a union |
| `DynamicStatistics` | Serializer: `FlagsView`, a mask: `{ value, names, unnamed_bits }`, the name of each one-bit statistic set in it, and the bits none names, null when there are none |
| `handshake_info_t`, `DynamicInfo` | Serializer: `HandshakeInfoView`, `DynamicInfoView`, every member by its name, its C arrays as `std::array`s. Reflection counts a C array member as one member per element |
| `routing_l1_info_t` | Serializer: `RouterStateView`, only `state_manager`, the router's own part. The rest is the chip's, written once per chip by the routing table analysis |
| `EDMStatus`, `EriscSyncStep` | Serializer: the enumerator's name, from their tables (below), or the number as text. Described as text |
| `std::byte` | Interpreter: `ByteCounts`, the whole region: `size_bytes` and `nonzero_bytes` |
| `CodeProfilingTimerResult` | Interpreter: `CodeProfilingTimerView`, `timer`, then its members. Element `i` is timer bit `i`, so `timer` is that bit's enumerator, null past a word's bits. A `static_assert` fails the build when the kernel struct gains a member the view doesn't list |
| `FabricTelemetry` | Interpreter: this build's layout, `FabricTelemetryView`, every member by its name, listed for its `scratch` C array, every statistic as read, with `postcode` as an `EDMStatus`. Which statistics the router's ERISCs write is the area's analysis. A block of another version is another layout, so it's `OtherFabricTelemetryVersion`, its version and raw words. Each has its `kind` |
| A packet header | Interpreter: `PacketHeaderView`, its shared members, its command and its route, for every slot as read. The command and route are held as JSON, and so not yet described. Whether a slot was ever written, and the path its route takes, are the ring buffer's analysis (see [PACKET_PATH.md](PACKET_PATH.md)) |

Enchantum finds an enum's enumerators by searching a range of values, and `EDMStatus`'s and `EriscSyncStep`'s are
outside it, so their names are listed in `fabric_decode_enum_names.hpp`. The serializer fails the build for an enum
enchantum finds no enumerator of, so another such enum needs a `Serializer` the same way.

### Meaning analysis shares

Some meaning is needed by analysis as well as by the JSON, such as an enum value's name. It's written once as a named
function returning a typed result (`find_enum_name`), and analysis never reads JSON. A conclusion about a value, such
as whether a handshake completed or which telemetry statistics an ERISC writes, isn't the interpreter's: it's an
analysis, placed on the region's node as its `analysis` (see [ANALYSES.md](ANALYSES.md)).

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

| Where | `depth` | `credit_mode` |
| --- | --- | --- |
| A sender channel's fields | The channel's slots | Null |
| A receiver channel's fields | The channel's slots | The VC's credit mode on the ERISC in the path: `first_level_ack` where the VC has it, else `completion` |
| A downstream edge's fields | The slots of the sibling's sender channel the edge lands on. Null when it lands on the tensix mux | Null |
| The router's own fields | Null | Null |

### What each role shows

| Role | Beside `count` and `depth` |
| --- | --- |
| `sender_free_slots`, `vc2_sender_free_slots` | `unsent`: `depth - count`, the channel's packets not sent yet |
| `downstream_free_slots` | `uncredited`: `depth - count`, the edge's slots in the sibling not credited back yet |
| `receiver_pkts_sent` | `credit_mode`: `first_level_ack`, where the ERISC takes the count at the ack, or `completion`, where it takes it at retire |
| Any other count role | Nothing more |
| The ERISC sync (`multi_risc_teardown_sync`) | `value`, and the `phase` and `step` it says |
| Any other scratch register | Its type's interpreter's `value` |

A count above its depth can't be right: it was taken below zero, or given more than the channel holds. It's shown
with `signed`, the count sign-extended from the hardware count's width, and the derived value is null. The router
stage adds a `stream_count_out_of_range` finding for it.

## Adding a type

1. Register the type in the manifest's model, so a member can hold it (see the manifest's
[TYPE_REGISTRY.md](../../manifest/docs/TYPE_REGISTRY.md)). A plain struct of integers, enums and `std::array`s needs
nothing more: the serializer writes it.
2. If reflection can't read it, or its meaning is more than its members, give it a write-only `Serializer` with a wire
type in `fabric_decode_interpret.hpp`. Only if the meaning needs the value's context, specialize `Interpreter<T>`
instead, with its `Output`. `EveryRegisteredTypeIsShownAsDescribed` then checks it.
3. If analysis needs the same meaning, write it as a named function, and call it from both.
4. Add a test in `test_decode_interpret.cpp` when the interpreter reads its context.
