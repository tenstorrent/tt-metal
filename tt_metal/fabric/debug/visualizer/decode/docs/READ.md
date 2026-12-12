# Inputs, Capture Indexing & Typed Reading

## Role & Boundary

This layer is the **only** part of `decode/` that reads files, inspects the capture record's layout, or turns raw `.bin` bytes into typed values. Everything downstream operates on typed values (`RegionValues<T>`) and never touches raw bytes or record internals.

```mermaid
flowchart LR
    req(["DecodeRequest"]) --> load["load_decode_inputs"]
    load -- "DecodeInputs" --> idx["index_rank_capture"]
    idx -- "RankCapture / RouterCapture" --> read["read_region / read_ring_buffer"]
    member(["L1At#lt;T#gt; | StreamReg#lt;T#gt; | RingBuffer"]) --> read
    read --> out(["RegionValues#lt;T#gt;<br/>RegionReads | InactiveRegion | Unread"])
```

### Inputs & Capture Indexing

- **`load_decode_inputs`** loads the capture (`load_capture`, verifying the `.bin` size, BLAKE3 digest, and read bounds) and the manifest (`read_manifest_file`, running strict parsing and `validate_manifest`), then verifies that the capture's recorded manifest BLAKE3 matches the manifest bytes just parsed. Both loaders carry their file digests in `DecodeInputs` so `decode_rank` never touches the filesystem again.
- **`index_rank_capture`** pairs every local-chip router in the manifest with its capture record entries by canonical router path, building a `RankCapture` of `RouterCapture` instances in manifest order (plus `RankCapture::find_router` for cross-router lookups in rank analyses). Record entries with no matching manifest router are skipped and surfaced as pairing findings; duplicate chip or router entries in a record hard-fail decode.

Each `RouterCapture` determines its router's full-read status at construction:

```mermaid
flowchart TD
    start(["Paired router"]) --> in_rec{"In record?"}
    in_rec -- "No" --> nr1["NOT_READ (not_in_record)"]
    in_rec -- "Yes" --> chip{"Chip location"}
    chip -- "missing / arch_mismatch" --> nr2["NOT_READ"]
    chip -- "found" --> core{"Core location"}
    core -- "channel / core not found" --> nr3["NOT_READ"]
    core -- "found / core_mismatch" --> full{"Full-read pass"}
    full -- "Any read failed" --> partial["PARTIAL (l1 / register failed)"]
    full -- "All reads ok" --> complete["COMPLETE"]
```

Because capture stops a core's full pass at its first failed read, a `PARTIAL` router retains all reads before that failure and nothing after. Failed reads in timed rounds do not downgrade router status — they emit a finding while leaving the full pass intact.

### Typed Region Reading

- **`read_region(capture, L1At<T>)`** slices `num_elements` elements at `element_size` stride from the captured L1 (and any round reads) into `T`.
- **`read_region(capture, StreamReg<T>)`** masks the 32-bit register word by `read_mask` into `T` while keeping the unmasked word alongside it.
- **`read_ring_buffer<Header>(capture, RingBuffer)`** reads packet-header slots using the run's header type, resolved once from `fabric.packet_header` via `visit_run_packet_header_type`.

Every read returns `RegionValues<T>`, a three-way variant:

- **`RegionReads<T>`** (non-empty) — all successful reads in chronological order: each multi-sample round first, then the full read last (`find_full_read` extracts the full read when present). A multi-sampled region on a `PARTIAL` router whose full L1 read failed still yields its round reads, allowing activity analysis to run.
- **`InactiveRegion`** — raw bytes (L1) or raw word (stream register) for regions marked inactive in the manifest; never interpreted into values.
- **`Unread`** — carries an `UnreadCode` and diagnostic message. If the router itself was not read in full, missing regions inherit the router's reason (e.g., `chip_missing`) rather than generating redundant per-region reasons; otherwise region-specific reasons apply (`outside_captured_l1`, `register_not_captured`, `type_larger_than_element`).

---

## Policies & Invariants

- **Fail fast on inputs, never throw on chip state:** Input validation (`load_decode_inputs`) and self-contradictory capture records (duplicate register reads, wrong register/round byte length, missing `.bin` offset on a succeeded read, missing L1 read when no read failed, or a ring buffer disagreeing with `fabric.packet_header`) abort decode with exit status `2`. Missing hardware data or layout size mismatches become `Unread`, never exceptions.
- **Zero-copy spans:** `RouterCapture` indexes the full L1 read, register reads, and round reads by address using spans directly into `LoadedCapture`'s `mmap`'d `.bin` (valid for the lifetime of `DecodeInputs`).
- **Stateless reading:** `read_region` and `read_ring_buffer` store nothing across calls. The router walk reads every region once; analyses re-read only the specific regions they need directly from `RouterCapture`.
- **Single-read input digests:** Both manifest and capture record files are read and hashed once during `load_decode_inputs`; `decode_rank` performs no file I/O.
- **Little-endian host layout:** Device bytes are copied directly into trivially copyable registered types, guarded by a compile-time little-endian `static_assert`.

---

## Extending This Layer

- **Adding a new region wrapper type** (beside `L1At<T>`, `StreamReg<T>`, and `RingBuffer`):
  1. Add a `read_region` overload in `fabric_decode_read.hpp` returning `RegionValues<T>`.
  2. Handle the new wrapper in `decode_region` (`fabric_decode_router.cpp`); an exhaustive `static_assert` fails compilation until it is handled.
- **Adding a new `UnreadCode`:** Add the enumerator in `fabric_decode_capture.hpp` and classify its router vs. region finding mapping in `fabric_decode_findings.cpp`.
