# Value Interpretation & Region Decoding

## Role & Boundary

This layer translates typed device values from `read_region` / `read_ring_buffer` into human-readable, serializable types (`DecodedElement`, `ReadValue`, and `DecodedRegion`) without touching raw bytes or cross-region relationships. It is enforced at compile time across every type in `manifest::RegisteredTypes`.

```mermaid
flowchart LR
    vals(["RegionValues#lt;T#gt;"]) --> region["decode_l1_region /<br/>decode_stream_region"]
    ctx(["ValueContext<br/>rank facts, mesh, element index"]) --> interp["make_decoded_element<br/>(Reflection | Serializer#lt;T#gt; | Interpreter#lt;T#gt;)"]
    region --> interp
    region --> stream["decode_stream_count /<br/>decode_erisc_sync"]
    interp -- "DecodedElement / ByteCounts" --> out(["DecodedRegion<br/>Active | Inactive | Unread"])
    stream -- "StreamCount / EriscSync" --> out
```

### Three-Tier Value Dispatch

Every registered device type is shown through the narrowest mechanism that fits:

1. **Default reflection (`common/` serializer):** Plain integers, reflectable enums, `std::array`, and aggregate kernel structs need no decode-side code — `common/`'s serializer ([SERIALIZE.md](../../common/docs/SERIALIZE.md)) writes them directly by member name.
2. **Write-only `Serializer<T>`** (`fabric_decode_interpret.hpp`): Used when a kernel type's meaning is **context-free** but reflection cannot read it directly or its raw layout is misleading — such as unions, structs with constructors or C arrays, bitmask enums, sparse enums outside enchantum's default range (named via exhaustive switch tables in `fabric_decode_enum_names.hpp`), or router-local slices (e.g., `routing_l1_info_t` exposing only its per-router `state_manager`, leaving the shared chip table to rank analysis). Because it is a `Serializer<T>`, it applies everywhere `T` appears, including nested inside other kernel structs.
3. **`Interpreter<T>`** (`fabric_decode_interpret.hpp`): Reserved strictly for types that require `ValueContext` (manifest facts such as NOC layout or telemetry version, the router's mesh shape, or element index) or whole-region interpretation (`std::byte` → `ByteCounts`). Specializes `Output` plus either `interpret(value, context)` or `interpret_region(elements, context)`.

`DecodedElement` is a `std::variant` derived automatically at compile time from `manifest::RegisteredTypes` (flattening variant `Interpreter<T>::Output`s and unwrapping struct-wire `Serializer<T>`s so every struct alternative serializes with its discriminant). `make_decoded_element` converts any interpreted value into `DecodedElement`.

### Decode Types vs. Kernel Types

Decode reuses kernel types directly wherever reflection can read them, and only introduces decode-side types for one of two reasons:

- **Decoded domain representations** (e.g., `NocCommand`, `Route1d`/`Route2d`, `ChipRoutingTable`, `StreamCount`, `CodeProfilingTimerView`, `RouterStateView`): The kernel's on-wire layout is an untagged union, bit-packed word, shifted hop buffer, packed 64-bit NOC address, or padded super-struct whose meaning must be decoded before it can be serialized or displayed. These are not duplicates of kernel types and would exist even if every kernel struct were reflectable.
- **Reflection & enum-range mirrors** (e.g., `WorkerCoordinates`, `HandshakeInfoView`, `DynamicInfoView`, `FabricTelemetryView`, and the switch tables in `fabric_decode_enum_names.hpp`): The kernel type already has the right shape, but `reflect` cannot inspect structs with C arrays or user-declared constructors, and `enchantum`'s default ±256 scan range misses sparse enums (`EDMStatus`, `EriscSyncStep`). Every mirror carries compile-time drift guards (`static_assert` on size/extents or a default-free `-Wswitch`) and can be deleted if the upstream kernel type becomes reflectable (e.g., switching C arrays to `std::array`).

### Region Decoding & Stream Register Roles

`decode_l1_region` and `decode_stream_region` (`fabric_decode_router.hpp`) turn `RegionValues<T>` into `DecodedRegion` — a four-way variant (`DecodedActive`, `DecodedInactiveL1`, `DecodedInactiveReg`, `DecodedUnread`):

- **`DecodedActive`** carries an optional full `DecodedRead` and an optional list of `DecodedRoundRead`s (present only for `multi_sampled` regions). Each `DecodedRead` records its `.bin` offset, capture timestamp, and typed `ReadValue`:
  - **`L1Elements`** or **`ByteCounts`** for L1 and ring-buffer regions.
  - **`StreamCount`** for `StreamRole` count registers, decoded via `decode_stream_count` against `StreamRegisterFacts` (`describe_stream_register_facts` resolves channel or landing-edge slot depth and VC credit mode from the manifest path). Role-specific variants compute derived counts (such as `unsent`, `uncredited`, or `credit_mode`). Counts exceeding channel depth cannot be valid under normal wrap-free operation, so derived counts are omitted, the count is sign-extended from the hardware counter width, and a finding is emitted.
  - **`EriscSync`** for `MULTI_RISC_TEARDOWN_SYNC`, decoding phase and step from the hardware sync word (`read_erisc_sync`).
  - **`StreamValue`** for all other scratch stream registers, falling back to `make_decoded_element`.
- **`DecodedInactiveL1` / `DecodedInactiveReg`** preserve only `.bin` offset and raw byte counts or unmasked word, never interpreting inactive data.
- **`DecodedUnread`** records only the `UnreadCode` reason.

---

## Policies & Invariants

- **Single-value scope only:** A `Serializer<T>` or `Interpreter<T>` sees one typed value (or one `std::byte` span) and `ValueContext`. It never inspects raw bytes, another region, another round, or another router — any conclusion across values or against ERISC enable masks belongs in [ANALYSES.md](ANALYSES.md).
- **Never throws on device contents:** Arbitrary bit patterns from a corrupted or hung chip must still render cleanly. Unknown enumerators serialize as their numeric value (with a top-level region finding); unrecognized `FabricTelemetry` versions serialize as a distinct raw-words variant alternative.
- **Shared meaning stays typed:** Any semantic helper needed by both interpretation and analysis (such as `find_enum_name` or `read_erisc_sync`) lives as a named C++ function returning a typed value. Analyses never inspect JSON.
- **Compile-time drift checks:** A `static_assert` over `manifest::RegisteredTypes` fails the build if any registered type lacks both a serializer rule and an `Interpreter<T>`. Mirror wire/view structs carry `sizeof` / member-count `static_assert`s against their kernel structs, and sparse enum tables use default-free `switch` statements so new enumerators trigger compiler errors.
- **Router ring buffer headers:** Each type in `manifest::PacketHeaderTypes` requires an interpreter that returns `PacketHeaderView`.

---

## Extending This Layer

- **New registered device type:**
  1. Register the type in `manifest/` ([`manifest/docs/MODEL.md`](../../manifest/docs/MODEL.md)). If it is a plain reflectable integer, enum, array, or aggregate struct, no decode change is needed.
  2. If reflection cannot read it or its meaning is context-free, add a write-only `Serializer<T>` with a wire struct (and drift `static_assert`) in `fabric_decode_interpret.hpp`.
  3. Only if interpretation genuinely needs `ValueContext` or whole-region aggregation, specialize `Interpreter<T>` in `fabric_decode_interpret.hpp`.
- **New sparse enum (outside enchantum's range):** Add an exhaustive name switch in `fabric_decode_enum_names.hpp`, wire it into `find_enum_name`, and add a write-only `Serializer<E>` in `fabric_decode_interpret.hpp`.
- **New stream register role:** Handle the new `StreamRole` in `decode_stream_count` (or scratch role in `decode_stream_read_value`) and, if it needs manifest metadata, extend `describe_stream_register_facts` in `fabric_decode_stream_registers.{hpp,cpp}`.
