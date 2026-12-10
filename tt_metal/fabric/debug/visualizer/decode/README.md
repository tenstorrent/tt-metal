# Fabric decode

## Overview

Capture saves the bytes of a rank's router cores. Decode turns those bytes into values a person, or the visualizer,
can read.

- **What it takes:** one rank's capture (the record and its `.bin`, see capture's [README](../capture/README.md)), and
the manifest the capture was taken from (see the manifest's [README](../manifest/README.md)).
- **What it does:** it reads every region the manifest describes out of the captured bytes, as the region's own type.
It turns each value into JSON, judges whether each router was running, and runs the checks that need several routers,
such as comparing each chip's routing table copies.
- **What it outputs:** one decoded file per rank: the manifest as JSON, with each region's `decoded` value placed on
its node, each router's `analysis`, and the rank's findings.

Decode opens no chip, so it runs anywhere the files are, on the same build that wrote the manifest. A value it can't
read is recorded where the value would be, with the reason, and never stops decode. Only an input it can't use stops
it.

## Running it

`fabric_debug_tool` runs decode after capture, on every rank (see the visualizer's [README](../README.md)). To decode a
capture again, run `fabric_decode` through the run's `tt-run` command:

```bash
tt-run <the workload's options> build/tools/fabric_decode --capture-id <id>
```

| Option | Default | What it does |
| --- | --- | --- |
| `--capture <file>` | This rank's record of `--capture-id`, else of the newest capture in the newest run that has this rank's manifest | The capture record to decode. Its `.bin` is beside it |
| `--capture-id <id>` | | The capture to decode, when `--capture` isn't given |
| `--manifest <file>` | The manifest the capture record names, in the record's run folder | The manifest the capture was taken from |
| `--output <file>` | `fabric_decoded_rank_<r>_of_<n>.json` beside the capture record | Where to write the decoded file |
| `--replace` | Off | Replace the decoded file if it's already there |

It finds its rank and the logs folder the way capture does: `TT_RUN_RANK` (else `OMPI_COMM_WORLD_RANK`), and
`TT_METAL_LOGS_PATH` (else the working folder).

**Exit status:**

| Status | Meaning |
| --- | --- |
| 0 | Every router was read in full, every region decoded, and no finding is an error |
| 1 | The decoded file was written, but something is missing or wrong. Its findings say what |
| 2 | Decode failed and wrote nothing: an input it couldn't read, or inputs that don't belong together |

## Boundaries

Decode is a line of stages. Each stage takes plain inputs as arguments, gives one plain result, and keeps nothing
behind for a later stage. `decode_rank` calls them in order.

```mermaid
flowchart TD
    request(["DecodeRequest<br/>record path, manifest path"])

    subgraph inputs ["1. Inputs"]
        load["load_decode_inputs"]
    end
    subgraph pairing ["2. Rank capture"]
        index["index_rank_capture"]
    end
    subgraph router_stage ["5. Router stage, once per router"]
        walk["decode_router<br/>walks every region of the router"]
        read["3. Typed read<br/>read_region"]
        interpret["4. Interpretation<br/>Interpreter#lt;T#gt;"]
        walk -- "model member" --> read
        read -- "RegionValues#lt;T#gt;" --> walk
        walk -- "value + ValueContext" --> interpret
        interpret -- "JSON" --> walk
    end
    subgraph rank_analyses ["6. Rank analyses"]
        routing["analyze_routing_tables"]
        uncredited["analyze_uncredited_at_peer"]
    end
    subgraph file ["7. Decoded file"]
        make_json["make_decoded_json"]
        write["write_decoded_file"]
    end

    geometry["MeshGeometry<br/>built once per rank"]
    decoded_file[("fabric_decoded_rank_*.json")]

    request --> load
    load -- "DecodeInputs<br/>facts, record, mapped .bin" --> index
    index -- "RankCapture<br/>a RouterCapture per router" --> walk
    index -- "RankCapture" --> routing
    index -- "RankCapture" --> uncredited
    geometry -- "RankContext" --> walk
    walk -- "DecodedRouter" --> make_json
    routing -- "RoutingAnalysis" --> make_json
    uncredited -- "uncredited_at_peer per sender channel" --> make_json
    make_json --> write --> decoded_file
```

| Boundary | Takes | Gives | Owns |
| --- | --- | --- | --- |
| 1. Inputs | The request | `DecodeInputs` | Reading the files, and checking they belong together |
| 2. Rank capture | `DecodeInputs` | `RankCapture` | Pairing each manifest router with its record entries, and finding its bytes |
| 3. Typed read | A `RouterCapture` and a model member | `RegionValues<T>` | Turning bytes into values of the member's type |
| 4. Interpretation | One value and its `ValueContext` | JSON | What a value means to a person |
| 5. Router stage | A `RouterCapture` and the `RankContext` | `DecodedRouter` | Everything about one router: its regions, coverage, activity, directions and findings |
| 6. Rank analyses | The facts and the `RankCapture` | Their results and findings | Everything that needs more than one router |
| 7. Decoded file | `DecodedRank` and the facts | The decoded JSON | Where each result goes in the file |

Three rules hold across every boundary:

- **The model is the index.** A value is found from the model member that describes it, such as
`read_region(capture, router.fields[0].edm_status)`. Nothing is looked up by a path or a type name. Paths are written
only for the JSON.
- **Reading is a function, not a store.** A stage reads a region when it needs it. Nothing is cached by path for a
later stage to find again.
- **Only the inputs stop decode.** Once the inputs are loaded, a missing value becomes an `Unread` with its reason,
and a problem becomes a `Finding`. Neither is thrown.

### 1. Inputs

```mermaid
flowchart LR
    request(["DecodeRequest"]) --> load["load_decode_inputs"]
    load --> inputs(["DecodeInputs<br/>ManifestFile + LoadedCapture"])
    load -.->|fails| stop(["exit 2, no file"])
```

`load_decode_inputs` reads the manifest into the manifest's model with its strict reader, which also runs
`validate_manifest`. It reads the capture record and maps its `.bin`. Then it checks that they belong together: the
`.bin` must be the one the record names, and the manifest's BLAKE3 must be the one the record took it from.

**Why it's a boundary:** every later stage trusts its inputs. A manifest from another build, or a capture of another
manifest, fails here, before any value is read, instead of decoding into wrong values. The manifest's rules, such as
every ERISC of a receiver forwarding on the same VC, are checked here too, so no later stage checks them again.

### 2. Rank capture

```mermaid
flowchart LR
    inputs(["DecodeInputs"]) --> index["index_rank_capture"]
    index --> rank_capture(["RankCapture"])
    rank_capture --> router_capture(["RouterCapture per manifest router<br/>read status, L1 bytes,<br/>register reads, round reads"])
    index --> findings(["pairing findings"])
```

`index_rank_capture` pairs each manifest router with the record's entries for its chip and for it, by path, and
makes a `RouterCapture` for it. A `RouterCapture` works out how much of the router capture read (`COMPLETE`,
`PARTIAL` or `NOT_READ`, and why), and where its bytes are in the `.bin`: the full read's L1 and registers, by address,
and each round's reads of the multi-sampled regions. It copies no bytes. `RankCapture::find_router` finds another
router's capture by its `RouterRef`.

**Why it's a boundary:** this is the only stage that knows how the capture record is laid out. After it, a router's
bytes are asked for by address, and a stage that needs another router's capture asks the `RankCapture` for it.

Pairing and read status are in [READ.md](docs/READ.md).

### 3. Typed read

```mermaid
flowchart LR
    capture(["RouterCapture"]) --> read["read_region"]
    member(["L1At#lt;T#gt;, StreamReg#lt;T#gt;<br/>or RingBuffer"]) --> read
    read --> values(["RegionValues#lt;T#gt;<br/>reads | inactive | unread"])
```

`read_region` reads one region out of a router's capture as the region's own type. The type comes from the model
member: an `L1At<T>` is read as `T`, and a `StreamReg<T>`'s word is masked to the bits the router reads. A channel's
`RingBuffer` holds the run's packet header type, which the run picks, so `read_ring_buffer<Header>` takes it as an
argument, found once from the manifest.

A region gives one of three results:

- its reads: one per capture round that read it, when the manifest marks it multi-sampled, then the full read's;
- its bytes as they are, when the manifest marks it inactive, since nothing on this run writes it;
- `Unread`, with why: the router wasn't read, the region is outside the L1 capture read, a register wasn't read, or an
element is smaller than its type.

**Why it's a boundary:** this is the only place bytes become values. Everything after it sees typed values, never
bytes, and never names a type as a string.

What each kind of region gives, and why a region is unread, are in [READ.md](docs/READ.md).

### 4. Interpretation

```mermaid
flowchart LR
    value(["one value of type T"]) --> interpreter["make_shown, then write_json"]
    context(["ValueContext<br/>rank, mesh,<br/>path, element"]) --> interpreter
    interpreter --> json(["JSON"])
```

One value becomes what a person reads: an enum's name, a struct's members, a packet header's command and route. A
value is written by the visualizer's serializer, kernel structs included. A kernel type whose meaning is more than its
members, or that reflection can't read, has a write-only `Serializer` that holds its meaning. Only a meaning that needs
more than the value, such as which element of a region it is or the mesh a packet's route crosses, has an
`Interpreter<T>`, which reads it from the value's `ValueContext` and looks nothing up. The router stage builds the
context; the `RankContext` in it holds the facts and the `MeshGeometry`, which the analyses share.

An interpreter sees one value. It never sees bytes, another region, another round or another router: anything that
needs two values is analysis. It never throws, whatever the value holds. A `static_assert` over the manifest's
registered types checks that every one of them has a serializer rule or an interpreter, so a type added to the model
that neither can show fails to build until it has one.

**Why it's a boundary:** what a value means is kept apart from how it's read and where it goes. An interpreter can
be tested with a value and a context built by hand.

Each interpreter, the region shapes and the stream registers are in [INTERPRET.md](docs/INTERPRET.md), and a packet's
route and path in [PACKET_PATH.md](docs/PACKET_PATH.md).

### 5. Router stage

```mermaid
flowchart LR
    capture(["RouterCapture"]) --> decode_router["decode_router"]
    rank(["RankContext"]) --> decode_router
    decode_router --> decoded(["DecodedRouter<br/>regions, arch areas, coverage,<br/>activity, directions, findings"])
```

`decode_router` walks every region of one router once, with the manifest's `for_each_router_region`, then every arch
area with `for_each_arch_area`. The walk hands over each region as its typed member and its path. For each region it:

1. reads it (typed read);
2. interprets each element and puts them into the region's `decoded` shape (`make_decoded_region_json`);
3. counts it in the router's coverage: decoded, inactive or unread;
4. adds the region's findings: why it's unread, an enum value that names no enumerator, or a stream register's count
above its channel's slots.

Then it judges the router's activity from its heartbeat and telemetry reads, finds each VC's connected and live
directions, and checks whether each ERISC's handshake completed, which of its code profiling timers are on, and which
telemetry statistics it writes.

**Why it's a boundary:** a `DecodedRouter` holds only what one router's own capture and manifest entry give. It
carries nothing for a later stage to pick up, so the router stage can be read, and tested, on its own.

Activity, directions, handshakes, code profiling timers and telemetry statistics are in [ANALYSES.md](docs/ANALYSES.md).

### 6. Rank analyses

```mermaid
flowchart LR
    rank_capture(["RankCapture"]) --> routing["analyze_routing_tables"]
    facts(["ManifestFacts"]) --> routing
    rank_capture --> uncredited["analyze_uncredited_at_peer"]
    routing --> routing_result(["RoutingAnalysis<br/>each chip's table copies"])
    uncredited --> uncredited_result(["uncredited_at_peer<br/>per sender channel"])
    routing --> findings(["findings"])
    uncredited --> findings
```

A rank analysis needs more than one router, so it runs after the router stage, on the `RankCapture`, and reads each
router's regions itself:

- `analyze_routing_tables` groups each chip's routers by their routing table's bytes, so each chip's table is written
once, and finds where a copy, a chip's identity or a mesh's shape isn't what the manifest says.
- `analyze_uncredited_at_peer` works out, for each sender channel fed by a router on the same chip, how many of the
packets it sent are still waiting for their credits: from the producer's edge register and the channel's own free
slots register.

**Why it's a boundary:** each analysis is one function of the facts and the capture. It doesn't depend on the router
stage's results, and the router stage doesn't hold anything for it.

Both analyses, their findings and how to add one are in [ANALYSES.md](docs/ANALYSES.md).

### 7. Decoded file

```mermaid
flowchart LR
    rank(["DecodedRank"]) --> make_json["make_decoded_json"]
    facts(["ManifestFacts"]) --> make_json
    make_json --> json(["manifest JSON<br/>+ decoded + analysis"])
    json --> write["write_decoded_file"] --> file[("fabric_decoded_rank_*.json")]
```

`make_decoded_json` writes the manifest with the manifest's own writer, with each router's fields on its node. Then it
places each result on the node it's about:

- each region's `decoded` at the region's path below its router's node, and, for a region decode concludes something
about, such as a handshake, its `analysis`;
- each router core's copy of the arch areas in its `l1_areas`;
- each router's `analysis`: `capture`, `activity`, `directions` and `routing_table`;
- each sender channel's `analysis.uncredited_at_peer`, and each chip's `analysis.routing`;
- at the top: a `DecodedFileHeader` before the manifest's keys, with the file's version and kind, the manifest's
version, the inputs and their hashes, the capture and decode builds, and the rank's coverage; and after them a
`RankAnalysis` as `analysis`, with the vocabulary and the findings. The manifest's own `ManifestHeader` is left out.

An analysis result is a plain struct that holds exactly what its JSON shows. What decode adds to a node is a struct
too, whose members are the keys it adds, such as `NodeAnalysis<SenderChannelAnalysis>` for a channel's `analysis`;
`place_node_additions` writes it with the visualizer's serializer, `visualizer::write_json`
([common/docs/SERIALIZE.md](../common/docs/SERIALIZE.md)), and sets each member on the node by name. A member added to
a result is in the file with no writer edit, and the keys decode adds come from member names rather than strings. A
member that holds JSON something else wrote, such as a region's `decoded` or each chip's routing `table` (the
interpreter's output for the device-owned `routing_l1_info_t`), is written as it is. A finding's severity and origin
are looked up from its code as it's written, so they always agree with it. Each vocabulary list is a member of
`Vocabulary`: an `EnumNames<E>`, whose serializer lists the enum's names, or the routing table interpreter's list of
names, held as JSON.

`write_decoded_file` writes it to a temporary file and moves it into place, so a decoded file on disk is always whole.

**Why it's a boundary:** this is the only stage that knows the file's layout. Every stage before it gives typed
results, and paths are turned into JSON pointers only here.

## Where a change goes

| Change | Where |
| --- | --- |
| A new region of a router | The manifest's model (see its [MODEL.md](../manifest/docs/MODEL.md)). The walk reaches it, and typed read reads it, with no change in decode |
| A new type of value | Nothing, when the serializer can write it. Otherwise a `Serializer<T>`, or an `Interpreter<T>` when its meaning needs the context, in `fabric_decode_interpret` or beside its meaning; the build fails until it has one |
| A new meaning for one value | That type's interpreter |
| A check on one router | The router stage, as a region finding or a router analysis |
| A check across routers | A new rank analysis, called from `decode_rank`, with its result placed by `make_decoded_json` |
| A rule the manifest must keep | `validate_manifest`, in the manifest |

## Findings

A finding is what decode reports beside the values: a code from a closed set (`FindingCode`), a severity (error,
warning or info) and the paths of the nodes it's about. All of them are written in the file's top-level
`analysis.findings`, in order: the pairing's, then each router's, then the rank analyses'. A finding never stops
decode. An error finding makes the exit status 1.

## Source

| File | What it holds |
| --- | --- |
| `fabric_decode_inputs.{hpp,cpp}` | 1. Inputs: `DecodeRequest`, `DecodeInputs`, `load_decode_inputs` |
| `fabric_decode_capture.{hpp,cpp}` | 2. Rank capture: `RouterCapture`, `RankCapture`, `index_rank_capture`, `Unread` |
| `fabric_decode_read.{hpp,cpp}` | 3. Typed read: `read_region`, `read_ring_buffer`, `RegionValues<T>` |
| `fabric_decode_interpret.{hpp,cpp}` | 4. Interpretation: `RankContext`, `ValueContext`, `Interpreter<T>` for words, enums and structs |
| `fabric_decode_enum_names.hpp` | The names of the enums enchantum can't reach |
| `fabric_decode_packet_header.{hpp,cpp}` | A packet header's command and route, read as the router kernel reads them |
| `fabric_decode_packet_path.{hpp,cpp}` | A ring buffer slot's path: the hops its route takes, and each ring buffer's header slots analysis |
| `fabric_decode_mesh_geometry.{hpp,cpp}` | `MeshGeometry`: each mesh's coordinates, the step between chips, and the router that receives from a side |
| `fabric_decode_stream_registers.{hpp,cpp}` | What a stream register's value means, against its channel's facts |
| `fabric_decode_routing_table.{hpp,cpp}` | `routing_l1_info_t` as JSON |
| `fabric_decode_region_json.{hpp,cpp}` | A region's `decoded` shape: its reads, each element interpreted |
| `fabric_decode_router.{hpp,cpp}` | 5. Router stage: `decode_router`, `DecodedRouter` |
| `fabric_decode_activity.{hpp,cpp}` | Whether a router was running, from its heartbeat and telemetry |
| `fabric_decode_router_analysis.{hpp,cpp}` | A router's capture coverage, its VCs' directions, and its ERISCs' handshakes, code profiling timers and telemetry statistics |
| `fabric_decode_routing.{hpp,cpp}` | 6. Rank analysis: routing table copies per chip |
| `fabric_decode_uncredited_at_peer.{hpp,cpp}` | 6. Rank analysis: uncredited at peer per sender channel |
| `fabric_decode_findings.{hpp,cpp}` | `FindingCode`, severity, and the findings' JSON |
| `fabric_decode_rank.{hpp,cpp}` | `decode_rank`, the stage order, and 7. Decoded file: `make_decoded_json`, `write_decoded_file` |
| `fabric_decode_main.cpp` | The `fabric_decode` tool: options, finding the capture, the exit status |

The code builds as two targets:

- `fabric_decode_core`, everything but the tool. It links `fabric_capture_core`, for the manifest's model and reader
and for loading a capture. It opens no chip and starts nothing of the runtime, so it tests without devices.
- `fabric_decode`, the tool, in `build/tools`. Only the tool links the build identity, which it hands the core for the
decoded file.

## Testing

How the visualizer's tests are laid out and run is in the tests'
[README](../../../../../tests/tt_metal/tt_fabric/fabric_visualizer/README.md). Decode's tests are under
`tests/tt_metal/tt_fabric/fabric_visualizer/decode/`.

**Unit tests** (`unit/`, built as `fabric_decode_unit_tests`) need no device. They build the manifest's facts by
hand, and write captures with capture's own `.bin` writer:

- `test_decode_read.cpp`: typed read gives back each element at its stride, each round's read then the full read's,
an inactive region's bytes, a stream register's word under its read mask, each ring buffer slot as the run's header,
and the right `Unread` when the region, its router or the router's L1 wasn't read.
- `test_decode_interpret.cpp`: kernel structs as the serializer writes them, interpreters that read their context, and
the analyses beside them, such as a struct's every member by its name, a code profiling timer enabled by its ERISC, a slot's path starting at its own
router, and a slot never written.
- `test_decode_stream_registers.cpp`: a register's facts from where it sits, and uncredited at peer from two routers'
captures.
- `test_decode_mesh_geometry.cpp`: steps between chips, wrapping on a torus axis, and the router that receives from a
side.

Decode has no device checks. To check a change on hardware, decode a stuck workload, such as a ring, with and without
the change, and compare the two files: the same regions, the same JSON shapes and analysis keys, and every router read
in full. Values that come from a running router, such as its activity, differ from one capture to the next.
