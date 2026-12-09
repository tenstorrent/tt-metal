# Serializer

`fabric_visualizer_serialize.hpp` writes the visualizer's own types as JSON, reads them back, and describes what it
writes, with no code per struct. It reads a struct's members through reflection and handles them by an ordered list of
rules:

- `write_json(value)` writes any type a rule covers.
- `read_json<T>(value)` reads back what `write_json` writes, by the same rules, through the strict JSON reader
([JSON_READER.md](JSON_READER.md)).
- `describe<T>(definitions)` gives the shape `write_json` writes for any `T` ([DESCRIBE.md](DESCRIBE.md)).
- `take_struct_members<T>(object)` reads a struct's members, or a struct alternative's, out of an object that holds
other keys too.

The manifest is written this way ([manifest/docs/SERDE.md](../../manifest/docs/SERDE.md)), with serializers of its own
for its wrapper types.

## The rules

1. A type with a `Serializer`: that serializer.
2. An integer, bool or string: as it is.
3. An enum: its enumerator's name in lower case (`lower_enum_name`, in `fabric_visualizer_names.hpp`).
4. `std::optional<T>`: the value, or `null`.
5. `std::vector<T>`, `std::array<T, N>`: an array. A `std::vector<bool>`'s elements are bools.
6. A variant: the alternative it holds, by the first of these that fits it: a `Serializer`; an enum, as its
enumerator's name; an empty struct, as its `kind_name`; another struct, as `{"kind": kind_name, ...members}`.
7. Any other struct: an object of its members by name, in declaration order. A member the list the struct is an
element of writes (`is_written_by_list_v`) is left out, and such a struct is written only as that list's element.
8. Anything else doesn't compile.

Each rule is one `detail::Rule` specialization with a `write`, a `read` and a `describe`, and `find_serialize_rule`
picks a type's rule once, for all three. A variant's alternatives are handled the same way, by one `AlternativeWriter`
per alternative rule, picked by `find_alternative_rule`. So writing, reading and describing can't pick different rules
for a type, and a rule can't be added for one of them alone.

A variant's JSON always says which alternative it holds: a name for an enum or empty struct, `"kind"` for any other
struct. So an alternative with a `Serializer` is written (6a) but can't be read, and fails the build; hold it in a
struct alternative instead. The manifest's sender channel `producer` does that: `Worker` and `TensixMux` are written
`"worker"` and `"tensix_mux"`, and `SiblingRouter` holds the sibling's `RouterRef`:

```json
"producer": { "kind": "sibling_router", "router": "M0/C7/E0" }
```

So a member added to a type is written and read with no serializer edit, as long as its type is one a rule covers. A
type no rule covers fails the build rather than being written wrongly.

Rules 5 and 7 write through `make_range_elements_json` and `make_struct_members_json` in
`fabric_visualizer_reflect.hpp`. Code that needs a member's key, such as a path into the JSON, takes it from the same
header with `get_member_name<&T::member>()`, so its key and the serializer's are one name, and a rename fails to compile
where the member is named.

## A `Serializer`

A `Serializer<T>` gives one type a shape the rules don't. Every member of that type then gets the shape, and the
walker never names the struct that holds it. A specialization has

```cpp
static SerializedJson to_json(const T& value);
// Only when the type is read back too:
static T from_json(const JsonValueReader& value);
// When the type is in a file described for readers in other languages (DESCRIBE.md):
static TypeDescription describe(TypeDefinitions& definitions);
```

A specialization is in `tt::tt_fabric::visualizer`, beside the template, wherever the type it's for is defined.
`describe()` says what `to_json` writes, for `describe<T>()` ([DESCRIBE.md](DESCRIBE.md)), which fails to build for a
`Serializer` without one.

**A member a list writes.** A list's serializer can write one member of each element itself, such as the element's
key, and leave it out of the element's object. It sets `is_written_by_list_v` for the member's type, and rule 7 and
the reader then leave that member out. A struct with such a member is written only as the list's element: written
anywhere else, it fails the build. The manifest's `Key`, which a `KeyedList` writes as each element's key, is one.

## Reading strictly

Reading fails, naming the value by its JSON pointer:

| What | Why |
| --- | --- |
| A key a member doesn't read, or a member's key that's missing | The reader reads every member, and only its members |
| A value of the wrong JSON type, such as a number written as a string | The writer writes each type one way |
| An enum spelling that names no enumerator (`parse_lower_enum_name`) | The writer writes only names from the build's enums |
| A variant's name or `kind` that names none of its alternatives, or a name more than one enum alternative has | The writer writes each alternative so it reads back as itself |
| A fixed-size array with another number of elements | The writer writes every element |

## Tests

In `fabric_visualizer_common_unit_tests`, with no device: `Serialize.*` writes each rule on test-only types and reads
it back, with what a read refuses, and `VisualizerNames.*` the enum and kind spellings. The manifest's serializers have
their own tests ([manifest/docs/SERDE.md](../../manifest/docs/SERDE.md), Tests).
