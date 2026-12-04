# Source tables

Most of what the manifest records about a router is a value its kernel was fed: an L1 address, a stream register id, a
flag, a count. The manifest holds each of these in a typed fields struct, one member per value, and reads each member
through a **source table** in `fabric_manifest_fields.hpp`: one entry per member, saying which kernel argument feeds it.
`describe_router` reads the tables ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)). Facts that need logic beyond reading one
argument (computed facts) are code in `describe_router` instead.

[FIELDS.md](FIELDS.md) lists every member, generated from the tables. This doc explains what an entry says, how it's
read, and how the tables make sure nothing the kernel is fed goes unaccounted for.

## Fields in the manifest

Each ERISC a router runs on has its own fields, since the builder gives each ERISC its own arguments, so a fields block
is keyed by ERISC first. Each distinct block is written once, in the manifest's `field_sets`, and a router, channel or
edge names its block there by id ([FORMAT.md](FORMAT.md)). Some of ERISC0's router fields, from router `E0` on a T3K's
chip `C0`:

```json
"edm_status":              { "address": 98624, "num_elements": 1, "element_size": 4, "type": "EDMStatus",
                             "multi_sampled": null, "active": true },
"erisc_sync":              { "stream_id": 31, "address": 4290113536, "role": "multi_risc_teardown_sync",
                             "read_mask": 8191, "type": "unsigned int", "multi_sampled": null, "active": true },
"handshake_sender":        true,
"context_switch_interval": ...,
"my_direction":            "east"
```

An L1 region or stream register says where some router state is and the registered type it holds, for decode to read
([TYPE_REGISTRY.md](TYPE_REGISTRY.md)). A flag, number or enum is the value itself: what the kernel was configured with.

A member is `null` when the builder didn't allocate what it describes (an L1 address of 0, or the unused stream id), or
doesn't feed its argument on this run, such as a 2D-only argument on a 1D run.

## The tables

There's one fields struct, and one table, per place fields sit. Each is read once per router, channel or edge, and
within that once per ERISC, from the arguments the builder gave that ERISC ([BUILDER_HOOKS.md](BUILDER_HOOKS.md) covers
how those are recorded). Each ERISC's values are recorded as given: two ERISCs can differ, such as on which channels
each runs, and nothing checks that they agree.

| Table | Members | Sits at |
| --- | --- | --- |
| `SourceTable<RouterFields>` | 44 | `routers.<key>.fields` |
| `SourceTable<SenderChannelFields>` | 9 | `routers.<key>.channels.senders.vc<v>.ch<c>.fields` |
| `SourceTable<ReceiverChannelFields>` | 11 | `routers.<key>.channels.receivers.vc<v>.ch<c>.fields` |
| `SourceTable<DownstreamEdgeFields>` | 2 | `routers.<key>.intra_chip_downstream_edges.vc<v>.edge<n>.fields` |

Besides its `sources`, each table says what its fields belong to, `owner` (a `FieldsOwner`: `ROUTER`, `SENDER_CHANNEL`,
`RECEIVER_CHANNEL` or `DOWNSTREAM_EDGE`), and where they sit, `fields_path`. The owner decides how the table's
arguments are indexed, and names the table in the manifest's `field_categories`. `SourcedFieldsTypes` lists every
table's struct, and everything that covers all tables walks it (`for_each_source_table`): the compile-time checks, the
padding claims, `field_categories` and FIELDS.md.

The router's fields include what differs between its ERISCs by design, such as each one's role in the startup sync and
which channels it services.

## A member and its entry

A member's name is its JSON key, and its type says what the value is:

| Member type | Holds | Null when |
| --- | --- | --- |
| `std::optional<L1At<T>>` | An L1 region of `T`s, written as a region's keys | The builder fed address 0 |
| `std::optional<StreamReg<T>>` | A stream register whose value is a `T`, written as a register's keys | The builder fed the unused stream id |
| `uint32_t` | A number | |
| `bool` | A flag; any value but 0 or 1 fails | |
| An enum | A configuration enum's enumerator, written by name in lower case; a value that names none fails | |
| `std::optional` of the last three | The same, for an argument the builder feeds only in some configurations | It isn't fed |

`T` must be registered ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)); the region or register names it by its registered name.
An enum is a configuration value the kernel is given, so it isn't registered.

The struct's table, `SourceTable<Fields>::sources`, has one `MemberSource` per member, in declaration order. Its
`member` and `category` are wrapped in `Required`, which has no default, so an entry that leaves one out doesn't compile.

```cpp
{
    .member = "edm_status",
    .source = "EDM_STATUS_PTR_ADDR",
    .category = LIFECYCLE,
},
```

| Member | Says |
| --- | --- |
| `member` | The struct member it fills, and so the JSON key |
| `source` | Which value the kernel is fed holds the member (below) |
| `category` | What the member is for (below) |
| `role` | Stream register members only: the register's role, a `StreamRole` or a `ScratchRole` |
| `num_elements` | L1 members only: how many `T`s the region holds; 1 by default |
| `active_when` | Optional, L1 members only: the number or flag member of the same struct whose value, on the same ERISC, says whether the kernel writes the region (below) |

`sources_match_members<Fields>()`, a `static_assert` beside each table, checks the table against the struct: one entry
per member, in order and named as the member, a `role` on exactly the stream register members, `num_elements` above 1
only on an L1 member, an `active_when` only on an L1 member and naming a number or flag member, an optional on exactly
the gated non-region members, and every enumerator of a stream register's enum value under its role's read mask. A
member without an entry, or an entry for no member, fails the build.

### Source

A member is read from one of two places:

- `CompileTimeArg`: a compile-time argument, such as `"EDM_STATUS_PTR_ADDR"`. Almost every member is one.
- `RuntimeArg`: a runtime argument word, by its label. Runtime arguments are positional, so `describe_router` first
labels each ERISC's words with the walk the kernel reads them with (`parse_runtime_args` in
`fabric_manifest_runtime_args.hpp`, which runs `walk_router_runtime_args` from
`hostdevcommon/fabric_router_runtime_args.h`), such as `SENDER_CH_{}_CONNECTION_SEMAPHORE_ID`. Only sender channel
tables, by `COMPACT` index, and edge tables, by `VC_AND_EDGE`, use it: those are the parts the parser labels values
by.

A per-channel or per-edge argument's name has a `{}` for each index it takes, filled in for the channel or edge being
read. Its `ArgIndex` says which index:

| `ArgIndex` | Fills `{}` with | Example |
| --- | --- | --- |
| `NONE` | Nothing: the name has no `{}` | `EDM_STATUS_PTR_ADDR` |
| `COMPACT` | The channel's index over this router's own channel counts, as most per-channel arguments are indexed | `SENDER_CH_{}_IS_INJECTION` |
| `VC` | The channel's VC, for an argument the builder emits once per VC | `DISABLE_RX_CH{}_FORWARDING` |
| `FABRIC_POSITION` | The channel's index over the fabric's maximum counts, as the free-slots stream table is indexed | `SENDER_CHANNEL_{}_FREE_SLOTS_STREAM_ID` |
| `VC_AND_EDGE` | The edge's VC, then its edge number | `VC{}_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_{}_STREAM_ID` |

An edge's runtime arguments are indexed by edge too, though the kernel indexes them otherwise: by the edge's rank among
the set bits of `VC<v>_DOWNSTREAM_MASK`, with the NoC coordinates one byte per edge of a VC's `NOC_X` and `NOC_Y` words,
and the teardown semaphores after the earlier VCs' downstreams. The parser undoes that as it labels, so
`VC{}_DOWNSTREAM_EDGE_{}_NOC_X` is one edge's byte.

A `CompileTimeArg` the builder emits only in some configs names its gate, `emitted_when`: the compile-time argument
whose nonzero value makes the builder emit it, such as `CompileTimeArg{"MESH_X_SIZE", ArgIndex::NONE, "IS_2D_FABRIC"}`.
A gate is one argument for the whole router, so it has no `{}`. A member whose argument isn't emitted on this run is
`null`, so a gated member that isn't a region is a `std::optional`.

### Category

What the member is for, so a reader can group a router's fields. It isn't written in a fields block: the manifest writes
every member's category once, in `field_categories` ([FORMAT.md](FORMAT.md)), and FIELDS.md lists it too.

| Category | For |
| --- | --- |
| `LIFECYCLE` | Startup, handshake, sync and teardown, and which channels each ERISC runs |
| `KERNEL_PARAMS` | Settings the kernel runs with, such as context switching, NOC and command buffer choices, and credit amortization |
| `FLOW_CONTROL` | Moving packets: free slots, packet counts, and where credits return |
| `CONTROL_INFO` | How a producer connects to a channel: the connection's state, where the producer writes its details, and the semaphores the connection uses |
| `DIAGNOSTICS` | Telemetry, profiling and channel trimming capture |

## Reading a table

`describe_sourced_fields<Fields>` reads a table once per router, channel or edge, and within that once per ERISC:

1. **Read every entry's value.** The argument's name gets the channel's or edge's indices in its `{}`, and is read from
   this ERISC's arguments. An argument the builder doesn't emit on this run leaves its member `null`.
2. **Make each member** (`make_member`), by the member's type:

| Member | What the value becomes |
| --- | --- |
| L1 region | The region at that address, of `num_elements` `T`s. An address of 0 leaves it `null` |
| Stream register | The register for that stream id, checked against the stream assignment for the entry's role. `describe_stream_register` works out its address from the HAL, its read mask from its role, and whether it's active. The unused stream id leaves it `null` |
| Number | The value as it is |
| Flag | `true` or `false`. Anything other than 0 or 1 fails |
| Enum | The enumerator the value names. A value that names none fails |

**Active when.** A region the builder allocates can still go unwritten, because the option that writes it is off. An L1
member with an `active_when` gate is `active` only when the gate's value on the same ERISC is nonzero
(`is_member_written`); one without a gate is always active. So every value is read before any member is made. The
gates:

| Member | Gate | Why |
| --- | --- | --- |
| `perf_telemetry` | `perf_telemetry_mode` | Blackhole allocates the buffer even with bandwidth telemetry off, and the kernel writes it only with a recorder (`router_telemetry.hpp`'s `perf_recorder`) |
| `code_profiling` | `code_profiling_timers` | The kernel clears and fills the buffer only with some timer on |
| `channel_trimming_capture` | `channel_trimming_capture_enabled` | The kernel records usage only with the capture on. Its address is fed only then too, so the gate always holds where the member is set |

## Every kernel input is accounted for

`describe_router` reads every kernel input through `RouterArgs`, which claims each one it reads. Once the router is
described, `RouterArgs::fail_on_unclaimed` checks that every compile-time argument any ERISC is fed, every define, and
every runtime argument word (by its label, below) is one of:

- **Read in this run**, by a source table or by `describe_router`'s own code, such as `NUM_ACTIVE_ERISCS` or
`IS_SENDER_CHANNEL_{}_SERVICED`.
- **Padding**: fed for a channel, VC, edge, fabric position or teardown semaphore the router doesn't have. The builder
feeds these up to a fixed count (for channels, the fabric's maximum sender or receiver count), and the kernel never
runs the extra entries. `claim_router_padding` (`fabric_manifest_padding.hpp`) claims them without reading them, for
each source table's indexed arguments and for `describe_router`'s own (`k_describe_router_indexed_args`): each name
the builder feeds up to the fixed count (formatted by `format_arg_name`), except the names at the router's own parts,
which are the `FieldIndex` values `describe_router` read them at (`RouterFieldIndices`). One fed past the fixed count
is not padding and fails.
- **Left out on purpose**, listed in `k_unrecorded_compile_time_args`, `k_unrecorded_defines` or
`k_unrecorded_runtime_args` with a reason: recorded elsewhere (`NUM_LOCAL_EDMS` is the chip's `local_sync`), the same
on every router (`MAX_NUM_VCS`), not read by the kernel, or not yet described.

Otherwise fabric init fails, listing every such input. A new argument therefore can't slip past the manifest in a
config the manifest tests run: whoever adds it decides whether the manifest records it. An input that is both read and
listed as unrecorded fails too.

Unrecorded arguments are listed by pattern. Only `{}` stands for an index, so `TO_SENDER_{}_PKTS_ACKED_ID` covers every
channel's, while digits match only themselves: `VC2_RECEIVER_FREE_SLOTS_STREAM_ID` covers that argument and no other.
Defines match exactly.

Runtime arguments are positional, so `describe_router` labels each ERISC's words before reading any (`parse_runtime_args`
in `fabric_manifest_runtime_args.hpp`). The builder packs them, the kernel reads them and the manifest labels them with
one walk, `walk_router_runtime_args` in `hostdevcommon/fabric_router_runtime_args.h`, so the three can't differ on the
order. The walk is sized by the router's shape, which the manifest reads from the router's compile-time args with the
kernel's own reader (`read_router_shape` in `hostdevcommon/fabric_router_shape.h`: `MAX_NUM_SENDER_CHANNELS`,
`NUM_DOWNSTREAM_SENDERS_VC<v>`, VC1's block only when `ACTUAL_VC1_SENDER_CHANNELS` is nonzero, VC2's only when
`VC2_DOWNSTREAM_EDM_SIZE` is fed, the relay block only in UDM mode). It fails when the words run out early or some are
left over: the host then packed for another router shape than the kernel reads, and every later word is misread.

The manifest labels each value by the part of the router it belongs to:

| Words | Labelled |
| --- | --- |
| The sender channel arrays | By channel, such as `SENDER_CH_1_CONNECTION_SEMAPHORE_ID` |
| A VC's `DOWNSTREAM_MASK` | Not a value: it says which edge each of the VC's downstream words is, edge `e` for set bit `e - 1`, in bit order |
| A VC's buffer base, registration and location info arrays | By edge, such as `VC1_DOWNSTREAM_EDGE_2_BUFFER_BASE` |
| A VC's `NOC_X` and `NOC_Y` words | One value per edge, its byte, such as `VC1_DOWNSTREAM_EDGE_2_NOC_X` |
| The teardown semaphores | By edge, such as `VC1_DOWNSTREAM_EDGE_2_TEARDOWN_SEMAPHORE_ID`. A slot no edge takes is padding, labelled by slot (`DOWNSTREAM_3_TEARDOWN_SEMAPHORE_ID`) |
| The relay block | By name, such as `RELAY_BUFFER_BASE` |

Labelling fails for a mask whose set bits aren't as many as the VC's `NUM_DOWNSTREAM_SENDERS_VC<v>`, or that sets a slot
past a VC's four, and for a NoC word with a byte past the VC's edges. An edge the mask doesn't set has no values to
read, and a set bit with no edge leaves values nothing reads, so `describe_router` and the unclaimed check catch a mask
that isn't the router's edges.

The other checks:

- **A read argument must exist.** `RouterArgs` fails for one the builder didn't feed: "... reads ..., but ERISC<n>
wasn't given it".
- **A gated argument is fed exactly when its gate is on.** An entry with an `emitted_when` is read with that
gate: `RouterArgs` fails when the gate is on and the argument is missing, or the gate is off and it's fed.
- **At compile time** (`static_assert` in `fabric_manifest_fields.hpp`): each table matches its struct
(`sources_match_members`, above); an argument's `{}` count matches its `ArgIndex`, only a channel's or edge's table
uses indices or runtime arguments, a `COMPACT` index is only a channel's, and a runtime argument's only a sender
channel's (`sources_match_indexing`); each owner has one table (`each_owner_has_one_table`); and no table's argument
is also listed as unrecorded.

## Adding a field

1. Add a member to the fields struct for where it sits (`fabric_manifest_model.hpp`), and an entry for it to that
   struct's table at the same position, with its member name, source and category. If it's an L1 region an option can
   leave unwritten, give it the `active_when` gate that option's member is.
2. If it's an L1 region or stream register of a type that isn't registered yet, add the type to `RegisteredTypes`
   ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)). The build fails until you do. A configuration enum needs nothing unless
   enchantum can't find its enumerators.
3. If the argument was listed in `k_unrecorded_compile_time_args`, remove it from there. The compile-time check fails
   until you do.
4. Regenerate [FIELDS.md](FIELDS.md) (below). `ManifestDocs.UpToDate` fails until you do.

## Adding a table

A new place fields sit gets its own struct and table:

1. Add the fields struct (`fabric_manifest_model.hpp`) and the member that holds it, a `ByErisc<NewFields>`.
2. Add a `FieldsOwner` enumerator, and `SourceTable<NewFields>` with that `owner`, its `fields_path` and its `sources`,
   followed by `static_assert(sources_match_members<NewFields>())`.
3. Add `NewFields` to `SourcedFieldsTypes`. The compile-time checks fail until you do, since the new owner has no
   table; from then on the checks, padding claims, `field_categories` and FIELDS.md cover it.
4. Fill it in `describe_router` with `describe_sourced_fields<NewFields>`, and regenerate FIELDS.md.

## Regenerating FIELDS.md

`FIELDS.md` is generated from the source tables and the unrecorded lists. To update it, run the docs test with
`TT_METAL_FABRIC_MANIFEST_WRITE_DOCS` set to the file to write:

```bash
TT_METAL_FABRIC_MANIFEST_WRITE_DOCS=tt_metal/fabric/debug/visualizer/manifest/docs/FIELDS.md \
    ./build/test/tt_metal/tt_fabric/fabric_manifest_unit_tests --gtest_filter=ManifestDocs.*
```
