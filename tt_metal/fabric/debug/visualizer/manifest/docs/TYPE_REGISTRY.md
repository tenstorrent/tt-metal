# Type registry

`fabric_manifest_type_registry.hpp` lists every C++ type the manifest may name, and gives each one the name the
manifest writes and decode reads. Every L1 region and stream register in the manifest says which of these types its
bytes hold.

## The problem it solves

The manifest says where a router's state lives. Something also has to say what that state is, so that decode can turn
captured bytes into values. Fabric already defines what each piece of state is: the structs and enums the router kernel
and the host share, such as `EDMChannelWorkerLocationInfo` or `EDMStatus`.

So the manifest names the C++ type, and decode, built from the same commit as the run, reads the bytes straight into
that type. Nothing describes a struct's members a second time, and a decoder that uses a member compiles against it.

For that to work, a name has to meet three conditions:

1. **Decode has the type.** The writer must only write names of types decode can map back to.
2. **A name means one type.** Two types with one name would leave decode unable to tell which bytes it has.
3. **The type can be rebuilt from bytes.** Decode copies bytes into the type, so the type must be trivially copyable.

The type registry is how the build guarantees all three. It's one compile-time list of types. The manifest can only name
a type through the registry, and now decode has a list of actual types that it can map the manifest-stated types to.

## What gets registered

A type is registered when decode reads it out of captured bytes: the elements of an L1 region, or a stream register's
word.

| Group | Types |
| --- | --- |
| Words | `uint32_t`: single words, the credit counter arrays, the ETH firmware mailbox, and the counts in stream registers |
| Raw bytes | `std::byte`: what the manifest doesn't type, such as leftover L1 and the perf telemetry buffer |
| Enums in L1 or a stream register | `EDMStatus`, `TerminationSignal`, `ConnectionValue`, `CoordinatedEriscContextSwitchState` |
| Structs in L1 | `handshake_info_t`, `SenderChannelProducerCursor`, `EDMChannelWorkerLocationInfo`, `ChannelTrimmingOverrides`, `CodeProfilingTimerResult`, `FabricTelemetry`, `routing_l1_info_t` |
| Packet headers | Every packet header type fabric can pick for a run (`PacketHeaderTypes`) |

Some types are deliberately left out:

- **A type that only appears inside another one**, such as `WorkerXY` inside `EDMChannelWorkerLocationInfo`. Decode
reaches it through the outer type.
- **Configuration enums** the kernel is given as a value, such as its direction (`eth_chan_directions`) or a NoC
command buffer (`NocCmdBuf`). No captured bytes hold them: the manifest writes the value and its enumerator's name
directly, as an `enum` field.
- **Array types.** An array is a region with more than one element, so its element type is what's registered.

## Registering a type

Add the type to `RegisteredTypes`, in the group it belongs to. That's the only edit that makes a type nameable:

```cpp
using RegisteredTypes = typename detail::concat_type_lists<
    TypeList<
        // ...
        // Structs held in L1.
        erisc::datamover::handshake::handshake_info_t,
        SenderChannelProducerCursor,
        MyNewStruct,
        // ...
    PacketHeaderTypes>::type;
```

### What the build checks

| Check | Fails when | Message |
| --- | --- | --- |
| `get_manifest_type_name<T>()` | `T` isn't registered | "The manifest names only registered types: add T to RegisteredTypes" |
| `are_names_unique` | Two registered types have the same name once namespaces are dropped | "Two registered types have the same name without their namespaces" |
| `are_template_arguments_named` | A registered type's name lost a template argument (see "Quirks" below) | "A registered type's name lost a template argument that equals its default" |
| `are_trivially_copyable` | A registered type can't be copied from bytes | "Decode rebuilds a registered type from its bytes, so every registered type must be trivially copyable" |
| `registers_every_packet_header` | A packet header type fabric can pick isn't in `PacketHeaderTypes` | "A packet header type fabric can pick isn't in PacketHeaderTypes" |
| `stream_values_fit_mask<T>` | A `StreamReg<T>` member's `T` doesn't fit in a stream register's word | "A stream register holds one word, so its value fits in a uint32_t" |
| `sources_match_members<Fields>` | A `StreamReg<T>` member's `T` is an enum with a value outside the bits its role's read mask keeps | The `static_assert` after the source table fails |

All of these fail at compile time, so a type the manifest can't name never reaches a run.

## Registering a region

A region is a piece of router state the manifest describes: an L1 region or a stream register. Code that knows the
region's location registers it with `fabric_manifest_model.hpp`'s function, which returns the model's `content::L1`:

```cpp
// An L1 region of num_elements Ts, element_size bytes apart from address.
template <typename T>
content::L1 register_l1_region(uint32_t address, uint32_t num_elements = 1, uint32_t element_size = sizeof(T));
```

A fields struct's member names its region's type in its own type, before any router exists: `L1At<T>` is an L1 region
of `T`s, and `StreamReg<T>` a stream register holding a `T`. Each derives from its `content` type, and
`describe_router`'s `make_member` registers it once the kernel's argument gives the location.

Registering a region does two things, and nothing else:

1. **It returns the region**, with `T`'s registered name as its `type`.
2. **It checks `T`** at compile time: `T` must be registered. For a `StreamReg<T>` member, the source table's
   `static_assert` also checks that `T` fits in a word, with an enum's every value under its role's read mask.

Nothing is recorded anywhere. "Registering" means the region holds a registered type, so decode can read it.

What a region still needs is its location in this run: an L1 address, or the stream a register belongs to. Where that
comes from depends on where the region is registered.

## Where regions are registered

There are three places, each with its own source for the location:

| Where | Location comes from | Filled in by | Regions |
| --- | --- | --- | --- |
| A fields struct's member and its source table entry (`fabric_manifest_fields.hpp`) | The kernel argument the entry's `source` names: an L1 address, or a stream id | `describe_router`'s `make_member` | Every `L1At` and `StreamReg` member ([FIELDS.md](FIELDS.md)) |
| `describe_router` (`fabric_manifest_describe_router.cpp`) | The builder's state, or arguments `describe_router` reads itself | `describe_router`'s `describe_*` function, when it registers the region | Ring buffers, credit counter arrays, leftover L1, and stream-backed credits |
| Describe (`fabric_manifest_describe.cpp`) | The HAL and fabric's architecture constants | Describe's `describe_*` function, when it registers the region | Fabric telemetry, the routing table, the ETH firmware mailbox, base firmware words, the heartbeat word |

### 1. A fields struct's member

A source table is `constexpr`, built before any router exists, so it can't know the address. The member's type says
what region it is, and its entry names the argument that holds the location (`source`):

```cpp
// RouterFields, in fabric_manifest_model.hpp
std::optional<L1At<EDMStatus>> edm_status;    // one EDMStatus; the address is filled in later

// SourceTable<RouterFields>, in fabric_manifest_fields.hpp
{
    .member = "edm_status",
    .source = "EDM_STATUS_PTR_ADDR",              // the argument that holds the address
    .category = LIFECYCLE,
},
```

For each router, `describe_router` reads the argument `source` names, and `make_member` registers an `L1At<T>` with the
argument as its address. On a T3K, router `E0` on chip `C0` is fed `EDM_STATUS_PTR_ADDR = 98624`:

```cpp
// make_member, for an L1At<T> member
manifest::L1At<T> region{manifest::register_l1_region<T>(value, source.num_elements)};   // value is 98624
```

```json
"edm_status": { "address": 98624, "num_elements": 1, "element_size": 4, "type": "EDMStatus",
                "multi_sampled": null, "active": true }
```

A per-channel or per-edge entry names its argument with a `{}`, filled with the channel's index. For VC0 sender
channel 1, `conn_info`'s source `LOCAL_SENDER_CH_{}_CONN_INFO_ADDR` becomes `LOCAL_SENDER_CH_1_CONN_INFO_ADDR`.

A stream register's argument is a stream id, not an address, and its entry names the register's `role`.
`describe_router` first checks the id is the one the stream assignment gives that role (or, for a scratch role, the id
it pins), then `describe_stream_register` works out the address from the HAL (the stream's block, plus the role's
register's offset in it), the role's read mask, and whether the register is active.

```cpp
// RouterFields
std::optional<StreamReg<uint32_t>> erisc_sync;

// SourceTable<RouterFields>
{
    .member = "erisc_sync",
    .source = "MULTI_RISC_TEARDOWN_SYNC_STREAM_ID",
    .category = LIFECYCLE,
    .role = ScratchRole::MULTI_RISC_TEARDOWN_SYNC,
},
```

```json
"erisc_sync": { "stream_id": 31, "address": 4290113536, "role": "multi_risc_teardown_sync", "read_mask": 8191,
                "type": "unsigned int", "multi_sampled": null, "active": true }
```

An argument of 0, or the unused stream id, means the builder didn't allocate the buffer or register, and the member is
written as `null`.

### 2. `describe_router`, from the builder

Some regions aren't one argument the kernel is fed. `describe_router` works out their location from the builder's state,
or from several arguments, and registers them with it:

| Function | Region | Location |
| --- | --- | --- |
| `describe_ring_buffer` | A channel's ring buffer, as the run's packet header type with one element per slot | The channel's allocation entry (`SENDER_CH_<c>_ALLOC_ENTRY` or `RECEIVER_CH_<c>_ALLOC_ENTRY`), that entry's `LOCAL_ALLOC_ENTRY_<i>_BASE` and `_SLOTS`, and `CHANNEL_BUFFER_SIZE` as the slot size |
| `describe_l1_array<T>` | The four credit counter arrays, as `uint32_t` | Each array's base address argument, with the size taken from the spacing between them |
| `describe_leftover_l1` | Leftover L1, as `std::byte` | From the builder's `get_allocated_l1_end_address` to `max_l1_loading_size` |

```cpp
// describe_ring_buffer: the channel's allocation entry's address and slot count, and the slot size, typed as the header
// visit_packet_header_type picks for the run.
register_ring_buffer<Header>(address, num_slots, slot_size);
```

### 3. Describe, from the architecture

Regions the architecture fixes on every router core are registered once per manifest, in `arch.l1_areas`, one per
member of `ArchAreas`. `describe_arch_areas` picks the function for each:

| Function | Region | Location |
| --- | --- | --- |
| `describe_hal_l1_area<T>` | Fabric telemetry (`FabricTelemetry`), the routing table (`routing_l1_info_t`), the ETH firmware mailbox (`uint32_t`) | The HAL's address and size for the area. The size must hold a whole number of `T`s, which is `num_elements` |
| `describe_base_fw_word` | A base firmware word, as `uint32_t` | The HAL's Ethernet firmware mailbox values. `null` when the HAL gives none, as on Wormhole |
| `describe_heartbeat_word` | The router kernel's heartbeat word, as `uint32_t` | Fabric's heartbeat address for the architecture |

```cpp
// describe_hal_l1_area<FabricTelemetry>: as many FabricTelemetry as the HAL's area holds.
register_l1_region<T>(get_hal_l1_address(hal, area_id), area_size / sizeof(T));
```

### Choosing where to register a new region

- **The kernel is fed its address or stream id as one compile-time argument:** add an `L1At<T>` or `StreamReg<T>`
  member and its source table entry ([FIELD_TABLES.md](FIELD_TABLES.md)). `describe_router` fills in the location, and the field shows up in FIELDS.md.
- **The builder knows where it is, but no single argument says so:** register it in a `describe_router` helper
  function, with the location from the builder ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)).
- **The architecture fixes it on every router core:** add an `L1At<T>` member to `ArchAreas` (optional when some
  architectures don't have it), and its initializer in describe's `describe_arch_areas`, with the location from the HAL
  ([DESCRIBE.md](DESCRIBE.md)). The build fails until the member count in its `static_assert` is updated; the writer,
  the reader and `for_each_arch_area` pick the area up from the struct.

In every case, add the region's type to `RegisteredTypes` first if it isn't there; the build fails until you do.

## Names

A registered type's name is the compiler's spelling of it without its namespaces (`ttsl::short_type_name<T>`, from
`std::source_location`):

| Type | Name |
| --- | --- |
| `EDMStatus` | `EDMStatus` |
| `connection_interface::ConnectionValue` | `ConnectionValue` |
| `erisc::datamover::handshake::handshake_info_t` | `handshake_info_t` |
| `HybridMeshPacketHeaderT<68>` | `HybridMeshPacketHeaderT<68>` |
| `uint32_t` | `unsigned int` |
| `std::byte` | `byte` |
| `ChannelTrimmingOverrides` | `FabricDatapathUsageL1Results<true, 3, 10>` |

## How decode uses it

Decode is built from the same commit as the run, so it has the same `RegisteredTypes`. `visit_registered_type`, beside
`get_manifest_type_name`, turns a name back into a type by walking the list at compile time and comparing each type's
name. It calls its function with `std::type_identity<T>{}`, and returns false for a name no registered type has:

```cpp
template <typename OnType>
bool visit_registered_type(std::string_view name, OnType&& on_type);
```

The regions to read come from `fabric_manifest_regions.hpp`. `for_each_router_region` calls its function for every L1
region and stream register a router names, with the region's path below the router's node in a `PER_ROUTER` manifest,
such as `fields/erisc0/edm_status` or `channels/senders/vc0/ch1/ring_buffer`. Each region comes as the model holds it:
an `L1At<T>` or `StreamReg<T>`, so a reader knows `T` when it compiles, or a `RingBuffer` for a ring buffer, whose
header type the run picks and whose `type` names it. `for_each_arch_area` does the same for the areas in `arch.l1_areas`, which every router core
has its own copy of. Capture collects each router's stream registers through `for_each_router_region` too, so capture
and decode agree on which regions a router has.

The paths are written by `fabric_manifest_paths.hpp`, which reads their parts back too: `find_region_path_channel`,
`find_region_path_edge` and `find_region_path_erisc` give the channel, edge and ERISC a region's path names, or null
when it names none. A path's fixed parts, such as `channels` and `senders`, are the model's member names, taken from a
pointer to each member with `visualizer::get_member_name`, so they're the keys the serializer writes those members
under. The `Manifest_RegionPaths` check (`ManifestRegions.*` in the unit tests) holds the walk, the paths
and the JSON together: each region is at its path in the `PER_ROUTER` JSON, comes typed, and is a member of what its
path's parts name.

The rest of this section is a sketch of what decode does with a region.

An L1 region is `num_elements` elements, `element_size` bytes apart from `address`. Element `i` is the `sizeof(T)`
bytes at `address + i * element_size`, copied into a `T`:

```cpp
// Element `i` of `region`, from the capture's copy of the core's L1.
template <typename T>
T read_element(std::span<const std::byte> l1, const Region& region, uint32_t i) {
    std::array<std::byte, sizeof(T)> bytes;
    std::memcpy(bytes.data(), l1.data() + region.address + (i * region.element_size), sizeof(T));
    return std::bit_cast<T>(bytes);
}

visit_registered_type(region.type, [&]<typename T>(std::type_identity<T>) {
    for (uint32_t i = 0; i < region.num_elements; ++i) {
        show(read_element<T>(l1, region, i));
    }
});
```

A stream register is one word at `address`. Decode keeps the word under `read_mask`, the bits the router reads, since
the bits outside it can hold other state, and reads that value as the register's type.

How decode then shows a type's members to a person is decode's own concern. The registry only gets it the type.

## Quirks

**A default template argument drops out of the name.** The compiler leaves out a template argument that equals its
default: `LowLatencyPacketHeaderT<0>` comes out as `LowLatencyPacketHeaderT<>`, and `HybridMeshPacketHeaderT<36>` as
`HybridMeshPacketHeaderT<>`. Those two names are written by hand, next to `manifest_type_name`. If a default changes, or
a new registered template uses its default, `are_template_arguments_named` fails on the `<>` and names what to add.

**An alias is named as what it aliases.** `uint32_t` is `unsigned int`, and `ChannelTrimmingOverrides` is
`FabricDatapathUsageL1Results<true, 3, 10>`. A reader looking for the alias in the manifest won't find it.

**Names drop namespaces.** Two registered types with the same name in different namespaces fail
`are_names_unique`. Give one of them a hand-written name, next to the two above.

**An element can be bigger than its type.** When `element_size` is larger than `sizeof(T)`, only the first `sizeof(T)`
bytes of each element are typed, and the rest are raw. A ring buffer slot is typed as the run's packet header, so the
header is the typed part and the payload after it stays raw.

**Host and device must lay a type out the same way.** Decode copies bytes the device wrote into the host's version of
the type. That holds for the registered types because they're the structs host and device already share, with
fixed-width members. A registered type with a pointer, a `size_t` or a `long` member would differ between the 64-bit
host and the 32-bit RISC-V cores.

**A new header size registers itself; a new header template doesn't.** `PacketHeaderTypes` expands each value in
`PKT_HDR_1D_EXTENSION_WORDS` into a `LowLatencyPacketHeaderT<N>`, and each value in `PKT_HDR_2D_ROUTE_BUFFER_SIZES` into
a `HybridMeshPacketHeaderT<N>`.

- **A new size for one of those templates** is registered with no edit.
- **A new header template**, such as a routing mode with its own header struct, has to be added to
`detail::packet_header_type_list` by hand, since that names the two templates. `registers_every_packet_header` fails the
build until it is: it walks fabric's own `for_each_packet_header_type` and checks each header it picks is registered.

**Configuration enums carry a name the manifest doesn't write.** An `enum` field keeps its enum's name
(`ttsl::short_type_name<E>`) in the model, for FIELDS.md and error messages. The manifest writes only the value and its
enumerator's name, so the unregistered enum's name never looks like a registered type to a reader.
