# Fabric capture

## Overview

When a fabric run hangs or misbehaves, the routers' state is on the chips: in each router core's L1 and registers.
Capture reads that state and saves it, so it can be decoded and looked at after the chips are reset.

- **What it takes:** one rank's fabric manifest, which the run wrote at fabric init (see the manifest's
[README](../manifest/README.md)). The manifest says which chips and routers the rank owned, where each router's core
is, the L1 range to read, and the address of every register to read.
- **What it does:** it opens the chips it can see through UMD, read only, and matches the manifest's chips and routers
to them. It reads every router's few multi-sampled regions a few rounds apart, to see which routers are still moving,
then reads each router core in full: its core registers, its whole L1, and its stream registers.
- **What it outputs:** two files per rank, in the run's folder:
  - a `.bin` holding the bytes it read;
  - a JSON record saying what it read and from where, where each read's bytes are in the `.bin`, and what it couldn't
  read and why.

Capture reads bytes and interprets nothing. Decode turns them into values, using the manifest. Capture runs as its own
process, so it works on a run that has exited, been killed or is stuck, and it needs no tt_metal runtime: it links
tt_metal only to read the manifest into its model, and opens the chips through UMD.

## Running it

Run the workload with `TT_METAL_FABRIC_GENERATE_MANIFEST=1`, so each rank writes its manifest. Then run `fabric_capture`, one process per rank, on the hosts the run ran on:

```bash
build/tools/fabric_capture --capture-id <id>
```

| Option | Default | What it does |
| --- | --- | --- |
| `--manifest <file>` | This rank's manifest in the newest run (see below) | The manifest to capture |
| `--capture-id <id>` | The UTC time now, such as `20261105T221500Z` | Names the capture's folder. Every rank captured together needs the same one |
| `--rounds <n>` | 3 | How many rounds of every router's multi-sampled regions come before any core is read in full. 0 reads each core in full only |
| `--round-interval-ms <ms>` | 1000 | The time between rounds |

Without `--manifest`, capture looks for this rank's manifest the way the run wrote it:

- **Its rank:** `TT_RUN_RANK`, else `OMPI_COMM_WORLD_RANK`, else 0. Its job's size: `OMPI_COMM_WORLD_SIZE`, else 1.
- **Its logs folder:** `TT_METAL_LOGS_PATH`, else the working folder.
- **The run:** the newest run under the logs folder that has the rank's manifest.

`TT_METAL_CLUSTER_ID`, when the run set it, names the host the same way in the record.

**Exit status:**

| Status | Meaning |
| --- | --- |
| 0 | Everything the manifest names on this rank was read |
| 1 | The files were written, but something wasn't read: a chip wasn't found, a core wasn't read, or a read failed. The record says what |
| 2 | Capture failed and wrote no record: an unreadable manifest, a capture that already exists, UMD failing to open, or a file it couldn't write |

### With tt-run

A multi-rank run is captured the way it ran: one capture process per rank, launched with the run's rank bindings (and
the same hosts), all with one capture id.

```bash
tt-run --rank-binding <the run's rank bindings> -- build/tools/fabric_capture --capture-id "$(date -u +%Y%m%dT%H%M%SZ)"
```

tt-run gives each process its rank (`TT_RUN_RANK`) on the host that rank ran on, so each finds its own manifest. Give
the id on the command line, rather than letting each rank default to its own start time, so every rank's files land in
one capture folder even when the ranks start a second apart.

Each process opens every chip it can see and reads only the chips its manifest owns, matching them by their unique id,
not by device number. So the numbering `TT_VISIBLE_DEVICES` gives doesn't matter, as long as the process can see the
rank's chips, which the run's rank bindings give it. Several capture processes can open the same chips at once.

### When to run it

- **After the run exits** is the main path: the run hangs or is killed, then capture runs. Routers keep running after
the host process is gone, so the rounds still show a stuck router.
- **Beside a stuck run** works too: capture opens its own UMD cluster read only, and doesn't disturb a live workload.
- **Before any reset.** A chip reset wipes L1. On Exabox, run capture in the same job as the workload, since the next
tt-sbatch job resets the galaxy first.

## Mental model

Capture goes from the manifest to the files in a few steps. Each step's result is a plain type, and each step works
only from the results before it.

```mermaid
flowchart LR
    manifest[("fabric_manifest_rank_*.json")]
    file["ManifestFile"]
    plan["CapturePlan<br/>PlannedChip → PlannedRouter"]
    identity["ManifestIdentity"]
    umd["UMD cluster<br/>UmdDeviceReader"]
    facts["ClusterFacts<br/>FoundChip, DiscoverySkippedCore"]
    targets["ChipTarget → RouterTarget"]
    rounds["CapturedRound per router"]
    core["CapturedCore<br/>CapturedRead"]
    router_record["RouterRecord<br/>RoundRecord, ReadRecord"]
    bin[(".bin")]
    record[("record .json<br/>CaptureRecord")]

    manifest --> file --> plan
    file --> identity
    umd --> facts
    plan --> targets
    facts --> targets
    targets --> rounds
    targets --> core --> router_record
    rounds -- "bytes" --> bin
    core -- "bytes" --> bin
    rounds --> router_record --> record
    identity --> record
```

1. **Read the manifest.** `read_manifest_file` reads it into the manifest's model with `parse_manifest_json`
   ([READER.md](../manifest/docs/READER.md)) and hashes the same bytes, into a `ManifestFile`, once. From it,

   `collect_capture_plan` takes what to read, the `CapturePlan`:
   - the architecture, the L1 range, the core registers (`CoreRegister`), and the arch areas the manifest marks
   `multi_sampled` (`MultiSampledRegion`: the heartbeat word and the telemetry area), which every router core shares;
   - the chips this rank owns (`PlannedChip`, by `asic_id`), each with its routers (`PlannedRouter`: path, Ethernet
   channel, the core the run launched it on, the address of every stream register its fields name, and its own
   regions the manifest marks `multi_sampled`, of which there are none yet).

    `collect_manifest_identity` takes which run it is from, the `ManifestIdentity`: run id, rank, world size, host, the
    run's commit, and the file's hash. Then the manifest is freed: nothing after this needs it.
2. **See what's there.** `UmdDeviceReader` opens every chip this process can see through UMD, read only.

   `collect_umd_cluster_facts` turns what UMD found into `ClusterFacts`: each chip (`FoundChip`) with its unique id,
    architecture and Ethernet core for each channel, and the Ethernet cores UMD's discovery skipped
    (`DiscoverySkippedCore`).
3. **Match the plan to the chips.** `resolve_capture_targets` pairs each `PlannedChip` with the `FoundChip` that has its

   `asic_id`, giving a `ChipTarget` with a `ChipLocation`, and each of its routers with the chip's core for its channel,
    giving a `RouterTarget` with a `CoreLocation`. A router whose location is `FOUND` or `CORE_MISMATCH` is read
    (`RouterTarget::is_read`), at the core the manifest names. No other router is read.
4. **Take the rounds.** `collect_rounds` reads every router that's read, `--rounds` times, `--round-interval-ms`

   apart. Each round (`sample_router`, a `CapturedRound`) reads the core registers, such as the wall clock, then each
    multi-sampled region: the arch areas', then the router's. The rounds come before any full read, so they show what
    was running when capture started. A read that fails ends the round, and the router isn't read in a later round.

   A router that moves at any point in the capture is live, and its L1 may be torn wherever its full read fell. One
    that doesn't move is stuck, and its L1 is consistent whenever it was read. Decode tells them apart from the rounds,
    by each region's role.
5. **Read each router core in full, one at a time.** `read_router_core` gives a `CapturedCore` of `CapturedRead`s: the

   core registers, the whole L1 range, then each stream register once. The first read that fails is the core's last.

   `CaptureBinWriter::append_router` writes the router's bytes to the `.bin` straight away, its rounds' and then its full
    read's, and keeps only where they went: a `RouterRecord` with its `RoundRecord`s and `ReadRecord`s, each read with
    its `.bin` offset. So memory holds one core's L1 at a time, and the rounds' few words, never a rank's L1.
6. **Write the files.** `CaptureBinWriter::finish` moves the finished `.bin` into place and gives its `FileDigest`: its
   name, size and hash. Then `write_capture_record` writes the `CaptureRecord`: the `ManifestIdentity`, the
   `CaptureMetadata` (the capture's id, commit, times, rounds and the cores discovery skipped), the `.bin`'s
   `FileDigest`, and each chip (`ChipRecord`) with each router's `RouterRecord`.

`capture_rank` is steps 1 and 3 to 6, given a reader and its facts, and returns a `CaptureResult`: the files'
paths and a `CaptureOutcome`, which the tool turns into its exit status. `fabric_capture_main.cpp` does step 2 and
calls it.

Reading a capture back is `load_capture`: it parses the record, maps the `.bin` beside it read only, and checks that
the `.bin` is the one the record names before giving out any bytes. `LoadedCapture::get_read_bytes` then gives each
read's bytes.

### What isn't read, and what fails

Capture records what it couldn't read and carries on, so one bad chip doesn't lose the rest of the rank. It fails only
when it can't trust what it would write.

| Case | What happens | In the record |
| --- | --- | --- |
| No chip has the manifest's `asic_id` | Its routers aren't read | The chip's `location` is `missing` |
| The chip is another architecture | Its routers aren't read: the manifest's addresses don't apply | `arch_mismatch` |
| UMD puts the router's channel at another core | The manifest's core is read, since that's where the run launched the router | The router's `location` is `core_mismatch`, with both cores |
| The chip has no core for the channel, or the manifest's core isn't an Ethernet core | Not read: a NOC read of a coordinate that isn't a core can hang the NOC | `channel_not_found` or `core_not_found` |
| UMD's discovery skipped the core | Read as usual | `discovery_skipped` is true |
| A round's read fails | Nothing more is read in that round, and the router isn't read in a later round. Its full read still happens | The read has an `error` and no `bin_offset` |
| A full read's read fails | Nothing more is read from that core, which bounds a remote read's timeout to one per core | The read has an `error` and no `bin_offset` |
| The manifest is unreadable, or `parse_manifest_json` refuses it: another kind, version or build, or a key it doesn't read or can't find | Fails, exit 2 | No files; the message names the key's JSON pointer |
| The manifest isn't in its run's folder | Fails: the capture's folder goes in the run's folder | No files |
| The capture's files already exist | Fails before any chip is read | No files |
| UMD doesn't open, or can't vouch for the chips' unique ids | Fails | No files |

## Files

### On disk

A capture's files go in its own folder, inside the folder of the run it captured:

```
<logs_dir>/generated/fabric_debug/runs/<run_id>/
    fabric_manifest_rank_<r>_of_<n>.json      one per rank on this host, written by the run
    captures/<capture_id>/
        fabric_capture_rank_<r>_of_<n>.json   the record
        fabric_capture_rank_<r>_of_<n>.bin    the bytes it read
```

`<r>` is the rank in the whole job plus 1, as in the manifest's name. A run can be captured many times, each time with
a new capture id, and a capture never replaces another: a name that's already there fails.

With tt-run across several hosts, each host holds its own ranks' manifests and captures, in a run folder of the same
name, since every rank of a run shares the run id. One capture id gives every host's capture folder the same name too,
so a later step can gather one capture from every host by those two names.

### The record

The record is JSON: a `CaptureRecord` as the visualizer's serializer writes it
([common/docs/SERIALIZE.md](../common/docs/SERIALIZE.md)), after its version and kind. Each struct is its members by
name, in declaration order; chips and routers are lists, each named by its path:

```json
{
  "capture_version": 1,
  "file_kind": "fabric_capture",
  "manifest": { "file": "fabric_manifest_rank_1_of_4.json", "blake3": "…", "run_id": "20261105T221500Z-1a2b3c4d",
                "mpi_rank": 0, "world_size": 4, "host_name": "…", "git_sha": "…" },
  "capture": { "capture_id": "20261105T223000Z", "git_sha": "…", "cluster_id": "…",
               "started_at": "2026-11-05T22:30:00Z", "finished_at": "2026-11-05T22:30:09Z",
               "rounds": { "num_rounds": 3, "interval_ms": 1000 }, "discovery_skipped_cores": [] },
  "bin": { "file": "fabric_capture_rank_1_of_4.bin", "size_bytes": 201326592, "blake3": "…" },
  "chips": [
    { "path": "M0/C7", "asic_id": "0x…", "reader_chip_id": 3, "location": "found",
      "routers": [
        { "target": {
            "router": { "path": "M0/C7/E0", "eth_chan": 0, "virtual_core": { "x": 20, "y": 25 },
                        "stream_register_addresses": [ … ], "multi_sampled_regions": [] },
            "reader_core": { "x": 20, "y": 25 }, "location": "found", "discovery_skipped": false },
          "rounds": [
            { "round": 0, "t_ns": …, "reads": [
                { "address": …, "size_bytes": 4, "t_ns": …, "bin_offset": 0, "error": null },
                …,
                { "address": …, "size_bytes": 160, "t_ns": …, "bin_offset": …, "error": null } ] },
            …
          ],
          "reads": [
            { "address": …, "size_bytes": 4, "t_ns": …, "bin_offset": …, "error": null },
            …,
            { "address": 0, "size_bytes": 524288, "t_ns": …, "bin_offset": …, "error": null },
            …
          ] }
      ] }
  ]
}
```

- A router's `target` is what capture planned from the manifest (`router`, with the manifest's `virtual_core`) and where
the reader found its core (`reader_core` and `location`).
- A round's `reads` are the core registers, in the manifest's order, then each multi-sampled region (the arch areas',
then the router's `multi_sampled_regions`). The full read's `reads` are the core registers, the whole L1, then each of
`stream_register_addresses`. A read is only an address and a size: which pass it belongs to is where it sits, and decode
finds what it read by its address in the manifest.
- Each read's bytes, a round's or the full read's, are `size_bytes` bytes at `bin_offset` in the `.bin`, as the device holds them (little endian).
A failed read has an `error` and no offset, and no bytes in the `.bin`.
- `t_ns` is on the capture process's steady clock: only differences between them mean anything.
- `capture.git_sha` is the commit capture was built from. The manifest's reader takes only a manifest its own build
wrote, so it's `manifest.git_sha`.

### Source

| File | What it holds |
| --- | --- |
| `fabric_capture.{hpp,cpp}` | `capture_rank`: the steps above, given a reader and its facts |
| `fabric_capture_manifest.{hpp,cpp}` | Reading the manifest: `ManifestFile`, `CapturePlan`, `ManifestIdentity` |
| `fabric_capture_device.hpp` | What a reader gives capture: `DeviceReader`, `ClusterFacts` |
| `fabric_capture_targets.{hpp,cpp}` | Matching the plan to the chips: `resolve_capture_targets` |
| `fabric_capture_reads.{hpp,cpp}` | The reads: `collect_rounds`, `sample_router`, `read_router_core`, `CaptureClock` |
| `fabric_capture_record.{hpp,cpp}` | The record and its JSON, both ways: `make_capture_record_json` and `parse_capture_record`, on the strict JSON reader |
| `fabric_capture_files.{hpp,cpp}` | Writing the files: their paths, `CaptureBinWriter`, `write_capture_record`, `make_capture_id` |
| `fabric_capture_load.{hpp,cpp}` | Reading a capture back: `load_capture` |
| `fabric_capture_utils.{hpp,cpp}` | BLAKE3 hashing |
| `fabric_capture_umd.{hpp,cpp}` | The only UMD code: `UmdDeviceReader`, `collect_umd_cluster_facts` |
| `fabric_capture_main.cpp` | The `fabric_capture` tool: options, finding the manifest, the exit status |

What the stages share is in [`../common`](../common): the file kinds and versions, the names of the folders and files
(`fabric_visualizer_files.hpp`), the commit the build came from (`fabric_visualizer_build_identity`), and the strict
JSON reader both the manifest's and the record's readers are built on (`fabric_visualizer_json_reader`,
[JSON_READER.md](../common/docs/JSON_READER.md)).

The code builds as three targets:

- `fabric_capture_core`, everything but UMD. It links tt_metal for the manifest's model and reader, the strict JSON
reader, nlohmann_json, TT::STL and BLAKE3. It starts nothing of the runtime, so it tests without devices.
- `fabric_capture_umd`, the UMD backend, on top of the core.
- `fabric_capture`, the tool, in `build/tools`.

## How it stays faithful

- **It only reads.** Its UMD cluster is never started or closed, so it resets nothing and writes nothing to a chip. It
maps no hugepages, so it doesn't take the host memory a run uses. How it uses UMD, and why, is in
[UMD.md](docs/UMD.md).
- **A record on disk means a complete capture.** The `.bin` is written to a temporary name and moved into place, then
the record is written the same way, last. A capture that fails before its `.bin` is finished leaves no files; one
whose record fails to write leaves a `.bin` with no record, which nothing reads.
- **Nothing is overwritten.** Files are moved into place with a hard link, which fails on a name that's already
there.
- **Each file names its parents.** The record holds the manifest's run id and hash, and the `.bin`'s size and hash, so
`load_capture` can refuse a `.bin` that isn't the one the record was written with.
- **The manifest is matched by unique id.** A chip is found by its `asic_id`, which UMD reads from the chip, so it
doesn't matter how the devices are numbered or which are visible. Capture fails if UMD can't vouch for those ids.

## Testing

How the visualizer's tests are laid out and run, for every component, is in the tests'
[README](../../../../../tests/tt_metal/tt_fabric/fabric_visualizer/README.md). This section covers what's specific to
capture. Its tests are under `tests/tt_metal/tt_fabric/fabric_visualizer/capture/`.

**Unit tests** (`unit/`, built as `fabric_capture_unit_tests`) need no device and link only `fabric_capture_core`.
They cover:

- matching: every `ChipLocation` and `CoreLocation` case;
- the files: each read's offset finds its bytes, a round's as well as the full read's, a capture never replaces
  another, and an unfinished `.bin` leaves nothing behind;
- the record: one with every optional part (rounds, a failed round read, a router with no rounds) reads back and
  writes again as the same JSON, and the reader fails on a key it doesn't read, a key it can't find, another kind or
  version, and a spelling the writer wouldn't write.

**Device checks** (`device/capture_live_checks.cpp`) run in every visualizer fixture, on the manifest that fixture's
fabric wrote. Each reads the manifest from its file, the way the capture tool does.

- `Capture_Plan` checks capture's plan against the live fabric: the ranks, the HAL's L1 range and core registers, the
  multi-sampled arch areas, and each router's channel, chip id and stream registers. It also matches the plan against
  `collect_umd_cluster_facts` on the cluster's UMD driver, which must find every router.
- The end-to-end checks run `capture_rank` on the whole rank and read the result back with `load_capture`:
  - `Capture_EndToEnd`: every router's rounds read the core registers and only the multi-sampled regions; its full
    read reads the core registers, the L1 and each stream register once; and every read's bytes come back as read.
  - `Capture_NoRounds`: zero rounds reads each core in full only.
  - `Capture_RecordsWhatItCouldNotRead`: a missing chip and a core whose full L1 read fails still give a capture,
    and the record says what's missing.
  - `Capture_StopsRoundsAtAFailedRead`: a failed round read ends that router's rounds, and its full read still
    happens.

  Each also reads the record it wrote back and writes it again, which must give the same JSON. They run only where
  every router's L1 on the rank adds up to 64 MiB or less, and skip on bigger clusters, such as a galaxy.

Mock chips don't read, so the end-to-end checks use `FakeDeviceReader`, a `DeviceReader` whose bytes come from each
read's chip, core and address. UMD's reads themselves need hardware, which these tests don't cover.

## Limits and future work

- **One process per manifest.** Capture runs per rank. A mode that captures every manifest on a host from one process
could be added as another way to pick manifests, without changing the library.
- **Discovery's skipped cores are incomplete.** UMD doesn't check Blackhole's Ethernet heartbeats during discovery, so
a Blackhole chip never reports a skipped core, and a core with a corrupt heartbeat signature is only logged.
The rounds show a stalled core either way.
- **One read per multi-sampled region per round.** A galaxy's rounds are a few thousand small reads each, well under a
second. Adjacent regions could be merged into one read if rounds are ever slow.
- **Gathering is a later stage.** Each host keeps its own captures. Bringing every host's captures to one place is
part of joining them.
