# Describe

The serializer ([SERIALIZE.md](SERIALIZE.md)) describes the JSON it writes for a type, from the type alone. A reader of
the JSON in another language, such as the UI's JavaScript, can then be checked against the C++ types that wrote it.

- `describe_type<T>()`, in `fabric_visualizer_serialize.hpp`, describes `T`: a `TypeDescription` of its JSON, with the
`TypeDefinitions` it refers to.
- `find_description_mismatches(json, description, definitions)`, in `fabric_visualizer_describe.hpp` with the
description types, lists where some JSON differs from a description.
- `make_json_schema(described)` and `make_typescript_declarations(described, root_name)` print a description.

## The rules

Each of the serializer's rules writes, reads and describes, in one `detail::Rule` specialization, and
`find_serialize_rule` picks a type's rule once for all three. So `describe<T>()` describes by the same rule
`write_json` writes by, and a rule can't be added for writing without saying how it's described:

| `write_json` writes | `describe` gives |
| --- | --- |
| 1. A type with a `Serializer`: its wire type, or its own writing | The wire type's shape, or what the `Serializer`'s `describe()` gives |
| 2. A bool, an integer, a string | A boolean, an integer, a string |
| 3. An enum: `lower_enum_name` | One of the enumerators' names, or a number as a string |
| 4. `std::optional<T>`: the value, or `null` | `T`'s shape, or null |
| 5. `std::vector<T>`, `std::array<T, N>`: an array | An array of `T`'s shape, of exactly `N` elements for a `std::array` |
| 6. A variant: its alternative, by 6a to 6d | Any one of its alternatives' shapes, each by the same 6a to 6d |
| 7. `NamedMembers<T>`: an object keyed by name | An object under any names, each value `T`'s shape; with a key enum, an object of exactly its names |
| 8. Any other struct: an object of its members | A definition: an object of exactly its members, every one required |

An enum value no enumerator names, such as a bitmask combination, is written as its number (`lower_enum_name`), so an
enum's description allows a number too.

A struct is described once, as a definition, and referred to by name wherever it appears, so a struct used in many
places, or one that holds itself, has one definition. Definitions are listed in the order the walk first reaches them.
A struct's name is reflect's `type_name`, without its namespace; a class template instance adds its arguments' names,
so `NodeAnalysis<SenderChannelAnalysis>` is `NodeAnalysisOfSenderChannelAnalysis` (`make_definition_name`). Two types
with one name fail rather than share a definition: rename one.

A struct alternative of a variant (6d) is written with its `kind`, so its description is an object of `kind` and its
members, in place rather than a definition: the same struct written outside a variant has no `kind`.

## A `Serializer`'s description

A `Serializer` with a wire type is described as its wire type, so nothing is described by hand, and its description
can't differ from what it writes. One that writes its type itself writes with code the rules can't see into, so it
says what its `to_json` writes:

```cpp
static SerializedJson to_json(const T& value);
static TypeDescription describe(TypeDefinitions& definitions);
```

It describes any type it writes inside with `describe<U>(definitions)`, so that type's definitions are added too, or,
when it writes a struct's members, with `describe_struct_definition<T>(definitions)`. A `Serializer` of this form
without a `describe()` fails the build where `describe` reaches it, as `write_json` fails on a type it can't write.

## Checking a description

A rule's writing and describing sit side by side in its `detail::Rule`, so a change to one is made beside the other,
and the rule tests check each rule's writing against its description. A `Serializer`'s `describe()` is written by hand,
beside its `to_json`, and could say something its `to_json` doesn't write. `find_description_mismatches` checks JSON
against a description, so a test that writes a value can check it against what `describe` says: `expect_written_as_described(value)`, in the tests' `serialize_checks.hpp`. A test that
writes whole files with the serializer checks them this way, so each `Serializer` is checked on what it writes.

Each mismatch names its JSON pointer:

```
/zeta is "z", not an integer
/alpha is missing
/extra is a key no member has
/named_or_shaped is "square", not one of 3 alternatives
```

## Printing

**JSON Schema** (draft 2020-12): the root's shape, with each definition under `$defs` and referred to by `$ref`. An
object has every member `required` and `additionalProperties: false`, so it says what the strict reader reads. An
object under any names has its values' shape as `additionalProperties`. A
variant is an `anyOf`, not a `oneOf`, since two enum alternatives can share a name and then both match.

**TypeScript**: an `export interface` for each definition, and the root as `export type <root_name>`:

| Description | TypeScript |
| --- | --- |
| Boolean, integer, string | `boolean`, `number`, `string` |
| Names | `"light" \| "dark_grey"`, with `` `${number}` `` for an enum |
| Array | `T[]` |
| Nullable | `T \| null` |
| Any one of | `A \| B` |
| An object in place, such as a variant's struct alternative | `{ kind: "square"; side: number; }` |
| An object under any names | `Record<string, T>` |
| A definition | Its interface's name |

## Tests

In `fabric_visualizer_common_unit_tests`, with no device: `Describe.*` describes each rule on test-only types, as a
JSON Schema, including a wire type and `NamedMembers`, checks what `write_json` writes for them against their
descriptions, checks what a mismatch reports,
including a `Serializer` whose `describe()` doesn't match its `to_json`, and prints TypeScript.
