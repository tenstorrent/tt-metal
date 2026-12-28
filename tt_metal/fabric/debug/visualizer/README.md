# Fabric Debug Visualizer

End-to-end tool for capturing, decoding, and inspecting the state of Tenstorrent fabric routers across every MPI rank when a fabric workload hangs.

The visualizer normalizes fabric state in two steps:

1. **Static normalization (`manifest/`):** Turns raw fabric bring-up state into a self-contained static fabric model per rank (`fabric_manifest_rank_<r>_of_<n>.json`), recording topology, router placement, L1/register layouts, and kernel parameters.
2. **Dynamic normalization (`capture/` → `decode/`):** Reads raw router L1 memory and stream registers off hung chips without interpreting them, then combines those bytes with the static manifest offline into a typed dynamic runtime model per rank (`fabric_decoded_rank_<r>_of_<n>.json`) with activity verdicts, flow-control analyses, routing tables, packet path traces, and findings.
3. **Interactive inspection (`ui/`):** Joins every rank's decoded file in the browser into zoomable mesh, chip, router, field, routing-table, and packet-path views.

---

## Architecture

```mermaid
flowchart LR
    bringup["Workload Bring-up<br/>(TT_METAL_FABRIC_GENERATE_MANIFEST=1)"] --> manifest["manifest/<br/>Static Fabric Model"]
    manifest -->|"fabric_manifest_rank_{r}_of_{n}.json"| capture["capture/<br/>Raw Device Read"]
    manifest -.->|"schema & layout"| decode
    capture -->|"fabric_capture_rank_{r}_of_{n}.{json,bin}"| decode["decode/<br/>Dynamic Runtime Model"]
    decode -->|"fabric_decoded_rank_{r}_of_{n}.json"| ui["ui/<br/>Browser Visualizer"]
    decode -.->|"--emit-ts → decoded_types.d.ts"| ui
    common["common/<br/>Reflective Serializer & .d.ts Emitter"] -.-> manifest
    common -.-> decode
```

| Component | Role | Docs |
| --- | --- | --- |
| **`manifest/`** | Describes a rank's static fabric topology, router memory map, and kernel inputs during fabric initialization, and validates static invariants. | [manifest/README.md](manifest/README.md) |
| **`capture/`** | Opens hung chips alongside the workload over UMD, samples multi-round heartbeats/telemetry, dumps router L1 + registers into a binary blob + JSON record. | [capture/README.md](capture/README.md) |
| **`decode/`** | Offline decoder: validates capture provenance, reads typed regions, interprets device structs, runs router/rank analyses and packet-path tracing, and emits `.d.ts` declarations. | [decode/README.md](decode/README.md) |
| **`ui/`** | Zero-build browser app + localhost Python server (`serve.py`) that joins all ranks into interactive hardware, chip, router, and packet-path views. | [ui/README.md](ui/README.md) |
| **`common/`** | Shared reflective JSON serialization, TypeScript declaration emitter, BLAKE3 file digests, and artifact path conventions. | [common/docs/SERIALIZE.md](common/docs/SERIALIZE.md) |

---

## End-to-End Workflow

```mermaid
flowchart LR
    s1["1. Run workload with<br/>TT_METAL_FABRIC_GENERATE_MANIFEST=1"] --> s2["2. On hang: run<br/>fabric_debug_tool.py"]
    s2 --> s3["3. Optional: archive with<br/>fabric_debug_tool_copy.py"]
    s3 --> s4["4. Inspect in browser via<br/>ui/serve.py"]
```

### 1. Run the workload with manifest generation enabled

```bash
export TT_METAL_FABRIC_GENERATE_MANIFEST=1
export TT_METAL_LOGS_PATH=<logs folder>
# Launch workload as usual (e.g. via tt-run or directly)
```

### 2. Capture and decode right after a hang

Run `fabric_debug_tool.py` immediately after the hang — before anything resets, uses, or rediscovers the chips (the hung workload may remain alive; capture only reads). Start it from the **same working directory**, with the **same `TT_METAL_LOGS_PATH`**, and using the **same build** as the workload so `tt-run` reuses its existing generated rank bindings under `generated/ttrun/` instead of rediscovering hardware.

Pass `fabric_debug_tool.py`'s options, then `--`, then the workload's `tt-run` command **without the program at the end**:

```bash
export TT_METAL_LOGS_PATH=<the workload's logs folder>
python3 $TT_METAL_HOME/tt_metal/fabric/debug/visualizer/fabric_debug_tool.py \
    -- tt-run --rank-binding rank_bindings.yaml --mpi-args "--tag-output"
```

For a single-process workload not launched with `tt-run`, omit `--` and the launcher command:

```bash
python3 $TT_METAL_HOME/tt_metal/fabric/debug/visualizer/fabric_debug_tool.py
```

| Option | Default | Effect |
| --- | --- | --- |
| `--capture-id <id>` | Current UTC timestamp (`YYYYMMDDTHHMMSSZ`) | Names the capture folder across every rank (cannot contain `/`). |
| `--rounds <n>` | `fabric_capture`'s default (`3`) | Number of multi-sample heartbeat/telemetry rounds before the full read. |
| `--round-interval-ms <ms>` | `fabric_capture`'s default (`1000`) | Delay between multi-sample rounds. |
| `--build-dir <dir>` | `$TT_METAL_HOME/build` | Build containing `tools/fabric_capture` and `tools/fabric_decode`. |
| `-- <command>` | Single local process | Workload's `tt-run` command without the program (`--force-rediscovery` is refused). |

**Exit status:** `0` if capture and decode succeeded cleanly on all ranks; `1` if files were written with missing reads or error findings; `2` on invalid options/setup or hard failure writing nothing; `126`/`127` if the command could not start; `128 + signal` if killed by a signal; otherwise `tt-run`'s exit status.

You can also invoke the stages individually (for example, to re-decode an existing capture without touching hardware):

```bash
tt-run <workload options> $TT_METAL_HOME/build/tools/fabric_capture --capture-id <id>
tt-run <workload options> $TT_METAL_HOME/build/tools/fabric_decode --capture-id <id>
```

### 3. Copy artifacts (optional)

When `fabric_debug_tool.py` succeeds, it prints a ready-to-run `fabric_debug_tool_copy.py` command to copy that capture (and its runs' manifests) atomically into `<dest>/<capture_id>/`:

```bash
python3 $TT_METAL_HOME/tt_metal/fabric/debug/visualizer/fabric_debug_tool_copy.py <capture_id> \
    --dest <dir> [--logs-path <path>]
```

It writes into a temporary directory first and renames into place on completion, exiting `0` on success and `2` if no matching capture was found or `<dest>/<capture_id>` already exists.

### 4. Inspect in the UI

```bash
# Local machine
python3 tt_metal/fabric/debug/visualizer/ui/serve.py --files-path <logs or copied folder>

# Remote host reached over SSH (prints the ssh -L tunnel command)
python3 tt_metal/fabric/debug/visualizer/ui/serve.py --files-path <logs or copied folder> --remote
```

See [ui/README.md](ui/README.md) for SSH tunneling options and local browser folder drop/pick.

---

## Artifacts & Cross-Stage Contracts

Each fabric run (one per sub-context) stores its files under `<logs>/generated/fabric_debug/runs/<run_id>/`:

```text
<logs>/generated/fabric_debug/runs/<run_id>/
  fabric_manifest_rank_<r>_of_<n>.json      static fabric model written at workload bring-up
  captures/<capture_id>/
    fabric_capture_rank_<r>_of_<n>.json     capture record, coverage, and region offsets
    fabric_capture_rank_<r>_of_<n>.bin      raw router L1 and register bytes
    fabric_decoded_rank_<r>_of_<n>.json     typed runtime values, analyses, paths, and findings
```

`fabric_debug_tool_copy.py` preserves the same `<run_id>/...` subtree under `<dest>/<capture_id>/`. When ranks run on hosts without a shared logs filesystem, each host stores its own ranks' files.

**Cross-stage integrity guarantees:**
- **Provenance binding:** Capture records the manifest's BLAKE3 digest and `.bin` digest; decode verifies exact manifest build identity, schema versions, and BLAKE3 hashes across all three input files before reading.
- **Typed contract sync:** The native build generates `fabric_visualizer/decoded_types.d.ts` in the build tree from the decoded output struct tree. [UI checks](ui/docs/MODEL.md#compile-time-contract-sync) use it to type-check all JS modules.

---

## Testing

See [`tests/tt_metal/tt_fabric/fabric_visualizer/README.md`](../../../../tests/tt_metal/tt_fabric/fabric_visualizer/README.md) for unit tests, mock-cluster and hardware device fixtures, UI type/unit checks, and CI coverage.
