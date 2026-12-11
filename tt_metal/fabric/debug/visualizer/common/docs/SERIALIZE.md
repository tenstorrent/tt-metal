# Shared Serialization & TypeScript Emission

This shared layer turns plain C++ data models into three locked outputs—JSON writing, strict JSON parsing, and TypeScript `.d.ts` declarations—from a single compile-time rule dispatch. What is written, read back, and typechecked in the UI cannot drift apart because all three are projected from the same types.

**Key files:** `fabric_visualizer_serialize.hpp`, `fabric_visualizer_reflect.hpp`, `fabric_visualizer_names.hpp`.

---

## Role & Boundary

Instead of maintaining separate hand-written JSON writers, parsers, and TypeScript schemas per stage, every visualizer stage models its data as C++ types and routes them through `common/`:

```mermaid
flowchart LR
    PLAIN["Plain Reflectable Type T<br/>(structs · enums · containers · std::variant)"]
    COMPLEX["Non-Reflectable / Custom Type T<br/>(private fields · C arrays · path-formatted refs)"]
    SER["Serializer&lt;T&gt;<br/>to_wire() / from_wire()"]
    WIRE["Reflectable Wire Type"]

    RULE["Unified Rule Dispatch<br/>(generic reflection)"]
    W["write_json&lt;T&gt;()<br/>ordered JSON"]
    R["read_json&lt;T&gt;()<br/>strict parser"]
    TS["emit_ts&lt;T&gt;()<br/>TypeScript .d.ts"]

    PLAIN --> RULE
    COMPLEX --> SER --> WIRE --> RULE
    RULE --> W & R & TS
```

### How to Think About It

1. **The C++ type tree is the schema.** Plain reflectable types need zero serialization boilerplate. A single compile-time dispatch handles all three operations across the same supported categories (unsupported types fail to compile):
   - **Scalars & enums:** strings, integers, and booleans (no floats); enums serialize as lowercase names and emit named TS string-union aliases.
   - **Containers & maps:** `std::optional<T>` (`T | null`), `std::vector` / `std::array` (JSON arrays), string-keyed `std::map` (`Record<string, T>`), and dense enum-keyed `ByEnum<E, T>` (`Record<E, T>` in enum order).
   - **Plain structs:** reflectable aggregates serialize as JSON objects in declaration order and emit `export interface` declarations.
2. **Lower complex types to a reflectable `Wire` type, never to raw JSON.** Real fabric and C++ types often cannot or should not be reflected directly—they may have private members or constructors, contain C arrays or unions, carry compile-time type tags (`L1At<T>`), or belong on the wire as a formatted string (e.g., a router reference `"M0/C7/E0"`). If custom serializers manipulated raw JSON directly, `.d.ts` generation would break and writer/reader/schema drift would return. Instead, `Serializer<T>` is a thin adapter into the reflectable world: you write only the conversion between `T` and a reflectable `Wire` type (a string, struct, etc.), and generic reflection handles JSON writing, strict parsing, and `.d.ts` emission automatically.
3. **Natural discriminated unions for `std::variant`.** Stages use `std::variant` for mutually exclusive states. Rather than forcing awkward wrapper objects, alternatives encode by category into idiomatic JSON and TypeScript discriminated unions:
   - **Enums & empty tag structs:** strings (lowercase enum name or snake-case type name).
   - **Reflectable structs:** tagged objects (`{"kind": "<snake_case>", ...members}`).
   - **Lists:** JSON arrays (at most one list alternative per variant).
   - **Untagged scalars, `Serializer` types, and nested variants:** written directly by their own rule (write-only).
4. **Strict reading by default.** `read_json` validates exact JSON types, integer bit-width bounds, enum membership, missing keys, and unexpected extra keys, annotating errors with the failing JSON pointer. Stages with file-level envelopes (version/kind headers checked before parsing the body) use `require_exact_key` and `read_struct_members` so envelope parsing shares the same strictness.
5. **Direct `.d.ts` emission for static JS/TS typechecking.** Calling `emit_ts<Root>()` walks the type graph reachable from `Root` (following `Serializer<T>::Wire` automatically) and emits a standalone TypeScript declaration file of `export interface` and `export type` definitions in first-reached order—with exact literal unions for enums and `kind`-tagged variants, and no `any` or `unknown` escape hatches. External JS/TS consumers can typecheck directly against that generated file so renaming a field or adding an enum value breaks typechecking immediately rather than failing silently at runtime.

---

## Policies & Invariants

- **One dispatch drives all three outputs.** Never add a separate JSON writer, hand-written parser, or parallel TypeScript schema printer for reflectable types—write, read, and `.d.ts` emission must stay locked together.
- **Keep `Serializer<T>` strictly Wire-only.** Custom serializers must lower `T` to a reflectable `Wire` type rather than building raw JSON objects, guaranteeing `.d.ts` output matches the actual wire format by construction.
- **Stay strict on read.** `read_json` must never silently ignore unknown keys, coerce incompatible types, or truncate out-of-range integers.
- **Keep `std::variant` encodings unambiguous.** Struct alternatives cannot declare a `kind` member, a variant may hold at most one list alternative, and enum/empty-struct alternatives must not collide on string names.
- **No floating-point fields.** Model types use integers and booleans only, avoiding JSON formatting and precision ambiguity.
- **Stay decoupled from `tt_metal` and stage domain types.** `common/` is header-only over `nlohmann_json` and `TT::STL` (with `BuildIdentity` isolated in its own tiny static library so commit changes recompile a single file). Stage-specific `Serializer<T>` specializations belong in the stage that owns `T`, never in `common/`.

---

## Extending This Layer

- **Adding a new domain type in a stage (the common case):** Model it as a plain reflectable struct, enum, `ByEnum`, or `std::variant`—no serializer code is needed.
- **Bridging a non-reflectable or custom-formatted stage type:** Specialize `visualizer::Serializer<T>` in that stage's header with `using Wire = ...`, `static Wire to_wire(const T&)`, and (if read back) `static T from_wire(const Wire&)`. Throw `std::invalid_argument` on invalid wire values so `read_json` annotates the failure with its JSON pointer. If `Wire` mirrors a non-reflectable upstream kernel struct, pair it with compile-time `static_assert` drift guards (`sizeof` / member counts).
- **Supporting a new generic container or type category in `common/`:** Add one case to the compile-time rule dispatch in `fabric_visualizer_serialize.hpp` and implement JSON write, strict read, and `.d.ts` emission together.

---

## Vetted Constraints

- **Write-only untagged variant alternatives.** Allowing untagged scalars, `Serializer` types, or nested variants inside `std::variant` keeps write-only output schemas (such as heterogeneous decoded values) clean without artificial wrapper structs. `read_json` rejects such variants at compile time because untagged values cannot be disambiguated on parse; wrap alternatives in tagged structs whenever round-trip reading is required.
- **Flat TypeScript declaration namespace.** `emit_ts` hoists every reflectable struct and enum into a single top-level `.d.ts` namespace (folding template arguments into the generated name) and fails at generation time if two distinct types resolve to the same name. Specialize `visualizer::TsName<T>` when a nested or generic type needs a distinct top-level declaration name.
