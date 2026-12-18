# Fabric Capture

Captures raw router core state from live or hung hardware for one rank, guided solely by that rank's fabric manifest ([`manifest/README.md`](../manifest/README.md)).

**Capture reads bytes and interprets nothing.** It takes a rank's manifest, locates the rank's chips and router cores on the cluster through UMD (read-only), samples multi-sampled regions across a few timed rounds, reads each router core in full, and writes a `.bin` byte stream alongside a JSON `CaptureRecord` describing every read and failure. It runs as a standalone process (`build/tools/fabric_capture`) with no `tt_metal` runtime initialization, so it works after a workload exits or is killed, or beside a hung run.

**NOTE**: Capture only makes sense to run if devices have NOT been reset after issues have occurred. If a reset has occurred, then device state (L1, registers) has been wiped, and the captured information will not be of any use.

---

## Usage

Run the workload with `TT_METAL_FABRIC_GENERATE_MANIFEST=1`, then run `fabric_capture` once per rank on the hosts where the run executed, before any chip reset:

```bash
# Single rank
build/tools/fabric_capture --capture-id <id>

# Multi-rank (use the same rank bindings and one shared capture id across all ranks)
tt-run --rank-binding <bindings> -- build/tools/fabric_capture --capture-id "$(date -u +%Y%m%dT%H%M%SZ)"
```

| Option | Default | Effect |
| --- | --- | --- |
| `--manifest <file>` | This rank's manifest in the newest run | Explicit manifest path to capture. |
| `--capture-id <id>` | Current UTC timestamp (e.g. `20261105T221500Z`) | Names the capture folder. Pass one explicit id across multi-rank jobs so all ranks land under the same folder name. |
| `--rounds <n>` | `3` | Timed rounds of multi-sampled regions taken before any full-core read (`0` skips rounds). |
| `--round-interval-ms <ms>` | `1000` | Delay between consecutive rounds. |

Without `--manifest`, capture locates this rank's manifest using the same environment variables as manifest generation: rank from `TT_RUN_RANK` (else `OMPI_COMM_WORLD_RANK`, else `0`), world size from `OMPI_COMM_WORLD_SIZE` (else `1`), and logs root from `TT_METAL_LOGS_PATH` (else the working directory). `TT_METAL_CLUSTER_ID`, if set, names the host in the capture record.

**When to run:** After a hung/killed run (routers keep running after host exit, so rounds still distinguish moving vs. stuck routers), beside a stuck run (read-only UMD access does not disturb it), and always **before any chip reset** (which wipes L1).

**Exit codes:**

- `0` — Every chip and router named for this rank in the manifest was read in full.
- `1` — Files were written, but at least one chip, core, or read had a recorded problem.
- `2` — Hard failure; no capture record was written.

**On-disk artifacts:** Written inside the captured run's folder, never overwriting an existing capture:

```
<logs_dir>/generated/fabric_debug/runs/<run_id>/
  fabric_manifest_rank_<r>_of_<n>.json
  captures/<capture_id>/
    fabric_capture_rank_<r>_of_<n>.json   # CaptureRecord (metadata, targets, read offsets, errors)
    fabric_capture_rank_<r>_of_<n>.bin    # Raw little-endian device bytes
```

---

## Architecture

`capture_rank` orchestrates the pipeline across four layers, given a `CaptureRequest`, a `DeviceReader`, `ClusterFacts`, and a `CaptureClock`:

```mermaid
flowchart LR
    manifest[("Manifest JSON")] --> plan["Plan & Target Resolution"]
    umd["Device Access (UMD)"] --> plan
    plan --> reads["Sampling & Core Reads"]
    umd --> reads
    reads --> storage["Storage, Record & Loader"]
    storage --> out[(".bin + CaptureRecord JSON")]
    out -. "load_capture" .-> storage
```

| Layer | Responsibility & Key Seams | Details |
| --- | --- | --- |
| **Plan & Target Resolution** | `read_manifest_file` parses and BLAKE3-hashes the manifest once; `collect_capture_plan` and `collect_manifest_identity` extract the compact `CapturePlan` and `ManifestIdentity` so the full manifest can be freed. `resolve_capture_targets` matches planned chips to `ClusterFacts` by `asic_id` and planned routers to discovered Ethernet cores, yielding `ChipTarget` and `RouterTarget`. | Below |
| **Device Access (UMD)** | Isolates all UMD code in `fabric_capture_umd`, leaving `fabric_capture_core` device-free. `UmdDeviceReader` implements `DeviceReader` (read-only L1 and register reads) and `collect_umd_cluster_facts` produces `ClusterFacts`. | [docs/UMD.md](docs/UMD.md) |
| **Sampling & Core Reads** | Two-pass hardware read schedule via `DeviceReader` and `CaptureClock`. `collect_rounds` (`sample_router`) reads core registers and all `multi_sampled` regions across every readable router first, then `read_router_core` reads each core in full (core registers, entire L1, deduplicated stream registers) one core at a time. | Below |
| **Storage, Record & Loader** | `CaptureBinWriter` streams each router's bytes to a temporary `.bin` with incremental BLAKE3 so RAM holds at most one core's L1 (plus small round buffers). `write_capture_record` serializes `CaptureRecord` via `common/`'s Wire serializer ([SERIALIZE.md](../common/docs/SERIALIZE.md)) after the `.bin` is finalized. `load_capture` / `LoadedCapture` parses the record, verifies the `.bin` size/hash and every read span, and serves read-only `mmap` slices downstream. | Below |

---

## Fault Handling Policy

Capture distinguishes **partial hardware problems** (recorded so one bad chip or link does not lose the rest of the rank) from **integrity/setup failures** (hard abort before writing a record):

| Situation | Policy | Exit |
| --- | --- | --- |
| Planned chip missing or wrong architecture | Chip skipped; routers not read, reason recorded on chip target. | `1` |
| Channel missing or manifest core not an Ethernet core | Core not read (NOC reads to non-cores can hang); reason recorded on router target. | `1` |
| Reader maps channel to a different core than manifest | Read at the **manifest's** core (where the run launched the router); both cores recorded as mismatch. | `1` |
| Discovery skipped the core | Read as usual; flagged on router target and listed in capture metadata. | `0` or `1` |
| A round read throws | Ends that round and skips further rounds for that router; full-core read still runs. | `1` |
| A full-core read throws | Stops remaining reads for that core (bounds remote timeouts to one per core); error recorded with no `.bin` offset. | `1` |
| Unreadable/rejected manifest, manifest outside its run folder, target capture files already exist, or UMD fails to open / vouch for chip IDs | Hard failure; no record written. | `2` |

---

## Cross-Cutting Policies

- **Zero semantic interpretation:** Capture does not know what L1 structs, fields, or counters mean. A read in the record is only an address, size, timestamp, and either a `.bin` offset or an error string; downstream decode resolves addresses back through the manifest.
- **Manifest-driven collection:** `collect_capture_plan` discovers stream registers and `multi_sampled` regions automatically via the manifest's canonical region walkers (`for_each_router_region`, `for_each_arch_area`). Adding new L1 fields, stream registers, or `multi_sampled` tags in `manifest/` requires **no changes** to `capture/`.
- **Read-only hardware access:** Capture never starts, resets, closes, or writes to chips. See [docs/UMD.md](docs/UMD.md) for the UMD lifecycle rules and Wormhole/Blackhole hardware constraints.
- **Atomic, non-overwriting lineage:** Files are written to sibling temporary files and published via hard link (failing rather than overwriting). The `.bin` is finalized before the `.json` record, so a record on disk guarantees a complete `.bin`, and the record binds both parent manifest and child `.bin` by BLAKE3 digest.
- **Unique-ID chip matching:** Chips are matched strictly by hardware `asic_id` rather than device index, making capture independent of `TT_VISIBLE_DEVICES` numbering.

---

## Extending Capture

Most new fabric features only require changes in `manifest/` and are captured automatically. Changes in `capture/` are needed only when extending the collection mechanics:

- **Adding a core register:** Extend `CoreRegister` collection in `fabric_capture_manifest.cpp` in the required hardware read order (e.g. `wall_clock_low` before `wall_clock_high` because reading the low word latches the high word).
- **Adding a new readable region kind:** Add a variant to `RegionKind` and handle it in `fabric_capture_reads.cpp`.
- **Adding or swapping a device backend:** Implement `DeviceReader` and produce `ClusterFacts` without leaking backend types into `fabric_capture_core` (see [docs/UMD.md](docs/UMD.md)).
- **Changing the** `CaptureRecord` **schema:** Update the record structs in `fabric_capture_record.hpp` (serialized automatically via `common/`'s Wire reflection rules) and bump `k_capture_version` in `common/fabric_visualizer_files.hpp` for breaking format changes.
