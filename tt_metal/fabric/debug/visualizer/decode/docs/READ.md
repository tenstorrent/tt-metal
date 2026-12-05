# Reading a capture

How decode gets from a capture's files to typed values: the rank capture (boundary 2 in decode's
[README](../README.md)) and typed read (boundary 3). Together they're the only code in decode that knows how the
capture record is laid out, and the only code that turns bytes into values.

```mermaid
flowchart LR
    inputs(["DecodeInputs<br/>facts, record, mapped .bin"]) --> index["index_rank_capture"]
    index --> rank_capture(["RankCapture"])
    rank_capture --> router_capture(["RouterCapture"])
    router_capture --> read["read_region"]
    member(["model member<br/>L1At#lt;T#gt;, StreamReg#lt;T#gt;, RingBuffer"]) --> read
    read --> values(["RegionValues#lt;T#gt;"])
```

## The rank capture

### Pairing

`index_rank_capture` pairs every router of every local chip in the manifest with the record's entries, by path, such
as `M0/C7/E0`. Each router gets a `RouterCapture`, in the manifest's order.

```mermaid
flowchart LR
    manifest_routers(["manifest routers<br/>local chips only"]) --> pair{"record entry<br/>at the same path?"}
    record(["record entries<br/>by path"]) --> pair
    pair -- "yes" --> paired(["RouterCapture<br/>with its record entry"])
    pair -- "no" --> unpaired(["RouterCapture<br/>NOT_READ: not_in_record"])
    record -- "left over" --> extra(["record_routers_not_in_manifest<br/>a finding each"])
```

Only local chips have routers in the manifest, and capture records only the chips the manifest says are local, so
every record entry normally pairs. A record entry no manifest router pairs with is listed in
`record_routers_not_in_manifest`, skipped, and reported as a `router_not_in_manifest` finding. A record that names a
chip or router twice fails decode.

### How much of a router was read

A `RouterCapture` works out its router's read status from the record when it's made:

```mermaid
flowchart TD
    start(["paired router"]) --> in_record{"record entry?"}
    in_record -- "no" --> not_in_record["NOT_READ<br/>not_in_record"]
    in_record -- "yes" --> chip{"chip location"}
    chip -- "missing" --> chip_missing["NOT_READ<br/>chip_missing"]
    chip -- "arch_mismatch" --> arch["NOT_READ<br/>chip_arch_mismatch"]
    chip -- "found" --> core{"core location"}
    core -- "channel_not_found" --> channel["NOT_READ<br/>channel_not_found"]
    core -- "core_not_found" --> core_missing["NOT_READ<br/>core_not_found"]
    core -- "found or core_mismatch" --> full{"full read"}
    full -- "a read failed" --> partial["PARTIAL<br/>l1_read_failed or register_read_failed"]
    full -- "every read worked" --> complete["COMPLETE"]
```

Capture stops a core's full read at its first failed read, so a `PARTIAL` router has the reads before the failure
and nothing after. The reason a router isn't `COMPLETE` is kept as an `Unread`, with capture's error text where there
is one.

A failed read in one of capture's rounds doesn't change the status. That round's later reads are missing, which is a
`round_read_failed` finding, but the router's full read still happened.

### What a RouterCapture holds

A `RouterCapture` copies no bytes. It holds spans into the mapped `.bin`, indexed for typed read:

| Getter | What it gives |
| --- | --- |
| `find_l1_read`, `get_l1_bytes` | The full read's L1 read: the manifest's whole Ethernet core L1, as one read |
| `find_register_read(address)` | The full read's read of a register, core or stream, and its word |
| `find_round_reads(address)` | Every round's read of a multi-sampled region that worked, in round order |
| `get_read_status`, `get_unread_reason` | How much of the router was read, and why not more |
| `get_ref`, `get_path`, `get_router` | Which router it is, and its manifest entry |

`RankCapture::find_router(ref)` gives another router's capture by its `RouterRef`. A rank analysis uses it to read a
second router, such as a sender channel's producer.

## Typed read

### One function per kind of region

The model's member says what type a region holds, so typed read needs no names and no lookups:

| Member | Read by | Each element |
| --- | --- | --- |
| `L1At<T>` | `read_region(capture, region)` | `sizeof(T)` bytes at `index * element_size`, copied into a `T` |
| `StreamReg<T>` | `read_region(capture, stream_register)` | The register's word under its `read_mask`, as a `T`. The whole word is kept beside it |
| `RingBuffer` | `read_ring_buffer<Header>(capture, ring_buffer)` | One slot, as the run's packet header type |

A ring buffer's header type is picked by the run, so the model can't name it. `visit_run_packet_header_type` finds it
once from `fabric.packet_header` and calls back with it, and every ring buffer of the run is read as that type.

`read_region` is a function of the capture and the member. It stores nothing: a stage reads a region when it needs
it. The router stage reads every region once, and an analysis reads the few it needs again.

### What a region gives

```mermaid
flowchart TD
    member(["region"]) --> active{"active?"}
    active -- "no" --> inactive(["InactiveRegion<br/>its bytes or word, as they are"])
    active -- "yes" --> fits{"bytes there,<br/>and T fits an element?"}
    fits -- "no" --> unread(["Unread<br/>with why"])
    fits -- "yes" --> reads(["RegionReads#lt;T#gt;<br/>each round's read, then the full read's"])
```

`RegionValues<T>` is one of three:

- **`RegionReads<T>`**, never empty: one `RegionRead` per round that read the region, when the manifest marks it
multi-sampled, then the full read's, when capture made it. Each read has its round (null for the full read), its
`t_ns`, where its bytes start in the `.bin`, and its elements. A stream register's read also has its whole word.
- **`InactiveRegion`**: the manifest marks the region inactive, since nothing on this run writes it. Its bytes, or its
word, are kept as they are, and nothing interprets them. The manifest's reader refuses an inactive region that's
multi-sampled, so an inactive region has no rounds.
- **`Unread`**: decode has no bytes of it, and says why.

A region of a router that was read has its own reasons to be unread:

| Code | When |
| --- | --- |
| `outside_captured_l1` | The region isn't inside the L1 capture read |
| `register_not_captured` | Capture didn't read a stream register the manifest names |
| `type_larger_than_element` | `T` is bigger than the region's element, so the region's layout isn't this build's |

When the router itself wasn't read in full, a region with no bytes takes the router's reason instead, such as
`chip_missing`, so every unread region of a missing chip says the same thing.

### The full read and the rounds

Capture reads every router's multi-sampled regions a few rounds apart, then reads each core in full. Typed read keeps
that order: the rounds first, the full read last. So:

- a region's last read is its full read, when there is one;
- a multi-sampled region of a router whose full read failed still has its rounds, which is how a router's activity is
judged when its L1 wasn't read;
- `find_full_read(values)` gives the full read's `RegionRead`, or null. An analysis that compares two registers, or
groups routing tables, reads the full read only.

### What fails decode

Typed read never fails on what the chips held. It fails only on a record that contradicts itself, which capture
doesn't write:

- a register read that isn't one word, or a round read that isn't its region's size;
- a read that worked but has no `.bin` offset;
- a full read with no L1 read, though none of its reads failed;
- a ring buffer that names another header type than the run's.

## Adding a kind of region

A new kind of member in the model, beside `L1At`, `StreamReg` and `RingBuffer`, needs a `read_region` overload here.
`decode_region` in `fabric_decode_router.cpp` ends with a `static_assert` that fails to build on a region type it
doesn't read, so the build says where it's missing.
