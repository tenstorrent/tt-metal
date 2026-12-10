# Serializer

`fabric_visualizer_serialize.hpp` writes the visualizer's own types as JSON, reads them back strictly, and emits
TypeScript declarations for them, with no per-struct boilerplate. It reflects struct members and dispatches through one
ordered rule table (`detail::Rule<T>`, selected by `find_serialize_rule<T>()`):

- `write_json(value)` writes any type covered by a rule.
- `read_json<T>(value, context)` reads back what `write_json` writes, rejecting missing keys, extra keys, wrong JSON
  types, and out-of-range integers, naming the value by its JSON pointer.
- `read_struct_members<T>(object, extra_keys, context)` reads a struct's members out of an object that also holds
  `extra_keys` verified separately by the caller (e.g. via `require_exact_key`).
- `emit_ts<T>(root_name)` formats TypeScript declarations (`export interface` / `export type`) directly from the same
  rule table.

## The rules

1. A type with a wire-type `Serializer<T>`: delegates `write`, `read`, and `emit_ts` to `Serializer<T>::Wire`.
2. Text (`std::string`, `std::string_view`) and integers/`bool`: as-is (`string`, `number`, `boolean`).
3. An enum: its enumerator's name in lower case (`lower_enum_name`), emitted as a named `export type` union.
4. `std::optional<T>`: the value, or `null` (`T | null`).
5. `std::vector<T>`, `std::array<T, N>`: JSON array (`T[]`). `std::vector<bool>` writes booleans.
6. `std::map<std::string, V>`: JSON object (`Record<string, V>`).
7. `ByEnum<E, V>`: JSON object keyed by every enumerator of dense enum `E` in enum order (`Record<E, V>`).
8. `std::variant<Alternatives...>`:
   - `VALUE` (write-only): `Serializer`, scalar, or nested variant -> written by its own rule.
   - `ENUM`: `lower_enum_name`.
   - `EMPTY`: `kind_name<T>()`.
   - `LIST`: JSON array (at most one per variant).
   - `STRUCT`: `{"kind": kind_name<T>(), ...members}`.
9. Any other reflectable struct: JSON object of its members in declaration order (`export interface`).
10. Anything else fails to compile (`has_serialize_rule<T>` is `false`).

## A `Serializer<T>`

`Serializer<T>` is wire-only: convert `T` to a `Wire` type that the rules already handle, so writing, reading, and
`emit_ts` stay in lockstep:

```cpp
template <>
struct Serializer<manifest::RouterRef> {
    using Wire = std::string;
    static Wire to_wire(const manifest::RouterRef& router);
    static manifest::RouterRef from_wire(const Wire& path);  // required only for read_json
};
```

Throw `std::invalid_argument` (or any `std::exception`) from `from_wire`; `Rule<T>::read` catches it and re-throws with
the document context and JSON pointer.

## Tests

In `fabric_visualizer_common_unit_tests` (no device, no `tt_metal`): `Serialize.*` tests writing, strict reading, and
error reporting across all rules; `EmitTs.*` tests direct TypeScript emission; `VisualizerNames.*` tests enum/kind
spellings.
