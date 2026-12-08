# Serde

Serde turns the model ([MODEL.md](MODEL.md)) into the manifest's JSON and back. Both directions are in
`fabric_manifest.cpp`, declared in `fabric_manifest.hpp`:

- `make_manifest_json(facts, layout)` writes a `ManifestFacts` as JSON.
- `parse_manifest_json(json)` reads the JSON back into the `ManifestFacts` it was made from.

They're inverses: for any manifest the writer writes, in either fields layout,

```cpp
make_manifest_json(parse_manifest_json(json), layout) == json
```

Serde reads nothing but the model and the JSON: no ControlPlane, cluster, HAL or builder. Every key name and the shape
of every block are decided here, with the spellings it shares with the rest of the manifest code in
`fabric_manifest_names.hpp` and `fabric_manifest_paths.hpp`, and the enum and kind spellings it shares with the decoded
file in `common/fabric_visualizer_names.hpp`. What each key means is [FORMAT.md](FORMAT.md)'s.

## How a block is written and read

The walker writes and reads `ManifestFacts` whole. Only the envelope before it, the keys that say how to read the
facts ([FORMAT.md](FORMAT.md), Overview), is written by hand (below).

**The walker** (`fabric_manifest_serialize.hpp`). `to_manifest_json<T>` writes any model type with no code per
struct: it reads a struct's members through reflection and writes them by an ordered list of rules.
`from_manifest_json<T>` reads back what it writes, by the same rules:

1. A type with a `ManifestSerializer`: that serializer.
2. An integer, bool or string: as it is.
3. An enum: its enumerator's name in lower case (`lower_enum_name`).
4. `std::optional<T>`: the value, or `null`.
5. `std::vector<T>`, `std::array<T, N>`: an array.
6. A variant: the alternative it holds, by the first of these that fits it: a `ManifestSerializer`; an enum, as its
enumerator's name; an empty struct, as its `kind_name`; another struct, as `{"kind": kind_name, ...members}`.
7. Any other struct: an object of its members by name, in declaration order. A member the list the struct is an
element of writes (`is_written_by_list_v`) is left out, and such a struct is written only as that list's element. The
manifest's one such member is a `Key`: a `KeyedList` writes it as the element's key rather than as a member.
8. Anything else doesn't compile.

A variant's JSON always says which alternative it holds: a name for an enum or empty struct, `"kind"` for any other
struct. So an alternative with a `ManifestSerializer` is written (6a) but can't be read, and fails the build; hold it
in a struct alternative instead. A sender channel's `producer` does that: `Worker` and `TensixMux` are written
`"worker"` and `"tensix_mux"`, and `SiblingRouter` holds the sibling's `RouterRef`:

```json
"producer": { "kind": "sibling_router", "router": "M0/C7/E0" }
```

So a member added to the model is written and read with no serde edit, as long as its type is one a rule covers. A
type no rule covers fails the build rather than being written wrongly.

**A `ManifestSerializer`** gives one type a shape the generic rules don't. Every member of that type then gets the
shape, and the walker never names the struct that holds it. `ByEnum<E, T>`, which a router's `credit_counters`
uses, holds a `T` per enumerator of `E` in an array, which rule 5 would write as an array. Its
serializer keys each entry by its enumerator's name instead:

```cpp
template <typename E, typename T>
struct ManifestSerializer<ByEnum<E, T>> {
    static ManifestJson to_json(const ByEnum<E, T>& by_enum) {
        ManifestJson out = ManifestJson::object();
        for (const E key : enchantum::values<E>) {
            out[visualizer::lower_enum_name(key)] = to_manifest_json(by_enum.get(key));
        }
        return out;
    }
    static ByEnum<E, T> from_json(const visualizer::JsonValueReader& value);  // the inverse
};
```

```json
"credit_counters": { "to_sender_ack": { ... }, "to_sender_completion": { ... }, ... }
```

The serializers:

| Type | JSON |
| --- | --- |
| `ByEnum<E, T>` | `{"<lower_enum_name>": T, ...}`, every enumerator in `E`'s order |
| `ByErisc<T>` | `{"erisc0": T, "erisc1": T, ...}`, in ERISC id order, and read in that order |
| `ByVc<T>` | `{"vc0": T, "vc1": T, ...}`, every VC it has, in VC order, and read in that order |
| `ByChannel<T>` | `{"ch0": T, "ch1": T, ...}`, in channel order, and read in that order |
| `KeyedList<T>` | `{"<key>": {...members but the key}, ...}`, in list order, each element keyed by its one `Key` member, which reading puts back. `KeySpelling<T>` spells the key: a `Key<std::string>` is its own text, a `DownstreamEdge`'s number is `edge<n>`, a `Mesh`'s id is `M<mesh_id>`, a `Chip`'s id is `C<chip_id>`, a `Router`'s key is `<direction><routing_plane>`, such as `E0`, and a `VcCreditTransport`'s VC is `vc<v>`. Two elements with one key fail the writer |
| `RouterRef` | Its path, `"M0/C7/E0"` |
| `SenderChannelRef` | Its path, `"M0/C7/E0/channels/senders/vc0/ch1"` |
| `BuildIdentity` | Its members; reading checks each is this build's |
| `HexU64` | `"0x"` and 16 hex digits (`make_asic_id_text`), such as a local chip's `asic_id` |
| `L1At<T>`, `StreamReg<T>` | A typed field's region or register, as its `content::L1` or `content::StreamReg`; reading fails on a `type` other than `T`'s registered name |
| `RingBuffer` | A channel's ring buffer, as its `content::L1`; reading fails on a `type` that isn't a packet header type |

The two refs write and read through `fabric_manifest_paths.hpp`. Reading a string that isn't a path of the right kind
fails naming it: `/meshes/M0/chips/C7/local/routers/E0/link/peer is "M0/C7", which is not a router path, such as M0/C7/E0`.

**By hand.** `make_manifest_json` writes the envelope, the version, file kind, vocabulary and field sets, then the
walker's `ManifestFacts` after it. `parse_manifest_json` checks the first three and has the walker read every other key
as a member of `ManifestFacts` (`take_manifest_members`), so a member added to `ManifestFacts` needs no edit here.

## Where meaning goes

The walker writes the model as it is, so what a reader needs to know about a value is in the model, where the walker
can see it, rather than in a string a serializer builds:

- **A unit or a kind is in the member's name**, such as `size_bytes`, `forwards_on_vc` or `serviced_by_eriscs`.
- **A fixed set of names is an enum.** It's written by name, and its list goes in the vocabulary.
- **A reference to another router or a sender channel is a `RouterRef` or `SenderChannelRef`**, written as its path.
Paths are the one string a serializer builds, since decode and the UI find routers and channels by them.
- **A shape the format wants is a wrapper type**, such as `ByErisc`, `ByVc` or `KeyedList`: one serializer per shape,
not one per struct.
- **Nothing is flattened.** A struct inside a struct is a nested object, so a block's keys are its struct's members.
- **Something that can be absent is a `std::optional`**, written as `null` rather than left out.

So the JSON's shape is decided by choosing the model's types. A new shape is a new wrapper type with its
`ManifestSerializer`, not code in the writer.

## The JSON

`make_manifest_json` writes the envelope first and then the facts in `ManifestFacts`' order, and the JSON keeps keys
in the order they're added:

| Key | Written by | From |
| --- | --- | --- |
| `manifest_version` | | `k_manifest_version` (`common/fabric_visualizer_files.hpp`), which readers check |
| `file_kind` | | `k_manifest_file_kind`, `"fabric_manifest"`, so a tool can tell the manifest apart |
| `vocabulary` | `make_vocabulary_json` | `k_vocabulary_lists` (below) |
| `field_sets` | `share_fields_blocks` | Every fields block the facts hold, each distinct one once (below) |
| `run` | The walker | `ManifestFacts::run` |
| `fabric` | The walker | `ManifestFacts::fabric` |
| `arch` | The walker | `ManifestFacts::arch` |
| `meshes` | The walker | `ManifestFacts::meshes` |

The blocks follow these conventions:

- **Keys** come from `fabric_manifest_names.hpp`: meshes are keyed `M<mesh_id>`, chips `C<chip_id>`, routers by
direction letter and routing plane, such as `E0`, and channels, edges and ERISCs `vc<v>`, `ch<c>`, `edge<n>` and
`erisc<n>`.
- **Enum values** are their enumerator's name in lower case, such as `"fabric_2d"` (`lower_enum_name`, in
`common/fabric_visualizer_names.hpp`). A value with no enumerator name,
such as a bitmask combination, is written as its number.
- **A reference** to another router or a sender channel is written as its path, such as `M0/C7/E0` or
`M0/C7/E0/channels/senders/vc0/ch1`, by the `RouterRef` and `SenderChannelRef` serializers.
- **Something that isn't there** is `null` rather than left out, such as a link with no peer or a field the builder
didn't allocate, or the `credit_transport` of a mesh on another host. A field the builder doesn't
emit on this run is left out of its fields block, which holds only the fields there are.
- **Each VC and channel** is keyed `vc<v>` and `ch<c>` by the `ByVc` and `ByChannel` serializers. Every VC the
router has is written, `{}` for one with nothing on it.
- **Values the builder gives each ERISC** are keyed `erisc<r>`: a router's `eriscs`, a receiver channel's
`forwards_on_vc` and `peer_receiver_slots`, and every fields block, by the `ByErisc` serializer.
- **Two entries with one key** fail the writer, such as two fields keyed alike.
- **Values are written as they are.** Serde copies what the describe steps worked out and computes nothing of its own.
A type name is already on the model, and a region can only be made for a registered type, so serde has nothing to look
up or check ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)).

## Fields layouts

`make_manifest_json` takes a `FieldsLayout`, which says how each fields block (a router's, a channel's or an edge's,
keyed by ERISC) is written:

| Layout | Writes |
| --- | --- |
| `SHARED`, the default | Each distinct block once, in `field_sets`, keyed `F<n>` in the order it was first written, and the block's id where it was. Manifests are written this way |
| `PER_ROUTER` | Each block in full where it is, and no `field_sets`. The decoded file embeds the manifest this way, since each of its field entries holds its own router's value |

Most blocks repeat: a run's routers mostly have the same fields as each other, and so do their channels and edges. On
a 32-chip galaxy, 1,008 blocks are 11 distinct ones. The model is the same either way: every router, channel and edge
keeps its own `fields`, and serde shares them only in the JSON.

The writer writes every block where it is, as `PER_ROUTER` does. Under `SHARED`, `share_fields_blocks` then makes one
pass over the facts the walker wrote: it swaps each `fields` for the id of its block, adding the block to `field_sets` the
first time it meets it. The pass visits blocks depth first in key order, which is the order they're written. Two
blocks are one only when their JSON is the same, key order included.

The reader takes either layout. A manifest with `field_sets` is `SHARED`: before reading, `inline_fields_blocks` swaps
each `fields` id back for its block and takes `field_sets` out, so the rest of the reader sees one layout. Each id must
name a block, and each block must be named. A manifest without `field_sets` is `PER_ROUTER`, and each `fields` must be
the block itself. Either way, each router, channel and edge gets its own copy of its block, and a problem inside a
block is named at the `fields` that holds it.

## Vocabulary

Some keys hold one of a fixed set of names, such as a channel's `status` or a stream register's `role`. `vocabulary` lists
every name each can hold, so a reader knows them all without the C++ enums.

The lists are `k_vocabulary_lists` in the model, one per enum, each every enumerator in lower case. A stream register's
`role` is a name from either `stream_role` or `scratch_role`, which share no names. An enum member of a fields block is
a label key too, such as `my_direction` (`eth_chan_direction`).

`field_categories` sits beside `vocabulary` in the envelope. The writer makes it from the source tables, and the reader
checks the file's matches, as it does `vocabulary`.

## Reading strictly

The reader is built on the visualizer's strict JSON reader
([common/docs/JSON_READER.md](../../common/docs/JSON_READER.md)), so it fails, naming the key by its JSON pointer:

- on a key it doesn't read, whatever its value: `Fabric manifest: /run has keys this reader doesn't read: /run/pid`;
- on a key it reads that's missing: `Fabric manifest: /meshes/M0/chips/C0/local/routers/E0/shape/num_active_eriscs is missing`.

Every key is required. Where the writer has nothing to write it writes `null`, and the reader reads that key as
nullable.

It also fails on:

| What | Why |
| --- | --- |
| Another `file_kind` or `manifest_version` | The file isn't a manifest, or not one this reader's format describes |
| A `run.build` other than this build's | The type names are the writing build's: `BuildIdentity`'s `ManifestSerializer` reads it as this build's own |
| An enum spelling that names no enumerator (`parse_lower_enum_name`) | The writer writes only names from the build's enums |
| A variant's name or `kind` that names none of its alternatives, or a name more than one enum alternative has | The writer writes each alternative so it reads back as itself |
| A fixed-size array with another number of elements | The writer writes every element |
| A key, path or `erisc<n>`, `ch<n>` or `vc<n>` the writer wouldn't write | Keys and paths parse with the parsers in `fabric_manifest_names.hpp` and `fabric_manifest_paths.hpp`, which accept only what the writer writes |
| A `fields` id `field_sets` doesn't have | The manifest refers to a block it doesn't hold |
| A `field_sets` block no `fields` names | The writer adds a block only when a `fields` names it |

The reader checks the format, not what its values mean. Once it has read the facts it runs `validate_manifest` on them
([MODEL.md](MODEL.md)), and fails on every rule they break, each as `Fabric manifest: <path> <message>`.

**Checked rather than read.** Some keys the writer derives rather than copies from the model. The reader checks each
against what the writer would write, rather than reading it into the model:

| Key | Checked against |
| --- | --- |
| `file_kind`, `manifest_version` | `k_manifest_file_kind`, `k_manifest_version` |
| `run.build` | This build's identity |
| `vocabulary` | The vocabulary this build writes |
| `field_categories` | The field categories this build's source tables give |

**What doesn't come back.** The reader gives back everything the writer writes. A few things the model holds aren't
written, so a model read back can differ from the one written, though writing it again gives the same JSON:

- A field with no content is written as `null`, so its category comes back as the default.
- Each router's per-VC channel and edge lists come back with one entry per VC up to `MAX_NUM_VCS`, as `describe_router`
fills them, whatever size a hand-built model gave them.

## Tests

- `Manifest_RoundTrip`, in every device fixture (`Visualizer*Fixture.Checks/Manifest_RoundTrip`): reads the manifest the run wrote and
writes it again in the `SHARED` layout, then writes the facts, reads them back and writes them again in each layout,
and checks both layouts read into the same facts. On a mismatch it prints the first operations of `json::diff`, each
naming the pointer that differs.
- In `fabric_manifest_unit_tests`, with no device: `ManifestRoundTrip.*` runs the same round trip on hand-built facts
with every optional part, `ManifestReader.*` each kind of failure above, `ManifestFieldSets.*` the fields layouts, and
`ManifestSerialize.*` each of the walker's rules, written and read back, on test-only types.

## Changing the format

1. A new model member needs nothing here when a rule covers its type. A shape no rule gives is a new wrapper type
with a `ManifestSerializer` in `fabric_manifest_serialize.hpp` (writing and its inverse reading), and a
`ManifestSerialize` test that writes and reads it back. A key's spelling is in `fabric_manifest_names.hpp`.
2. Update [FORMAT.md](FORMAT.md).
3. If readers can't take the new shape as it is, bump `k_manifest_version` in `common/fabric_visualizer_files.hpp`.
4. For a new label key, add a list to `k_vocabulary_lists`.
