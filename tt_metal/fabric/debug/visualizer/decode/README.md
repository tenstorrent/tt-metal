# Fabric Decode

Decodes one rank's raw hardware capture against its static fabric manifest into a typed dynamic runtime model (`DecodedFile`), and emits the TypeScript contract describing that model.

Decode is the second normalization step of the visualizer pipeline: `capture/` records raw device bytes without interpreting them, and `decode/` combines those bytes with the rank's manifest ([`manifest/README.md`](../manifest/README.md)) to produce typed region values, router and rank-wide analyses, packet path traces, and structured findings. It opens no chips and initializes no `tt_metal` runtime, so it runs offline anywhere the files are available using the same build that wrote the manifest.

---

## Usage

Run `fabric_decode` per rank (directly, via `tt-run`, or through `fabric_debug_tool.py`):

```bash
# Decode a capture across all ranks using the workload's tt-run options
tt-run <workload options> build/tools/fabric_decode --capture-id <id>

# Emit TypeScript declarations for DecodedFile (to stdout, or to --output)
cmake --build build --target fabric_visualizer_types  # build/fabric_visualizer/decoded_types.d.ts
build/tools/fabric_decode --emit-ts --output decoded.d.ts
```

| Option | Default | Effect |
| --- | --- | --- |
| `--capture <file>` | This rank's record for `--capture-id`, else the newest capture in the newest matching run | Explicit capture record JSON (its `.bin` must sit beside it). Mutually exclusive with `--capture-id`. |
| `--capture-id <id>` | — | Selects a specific capture when `--capture` is omitted. |
| `--manifest <file>` | The manifest named by the capture record in its run folder | Explicit manifest path to decode against. |
| `--output <file>` | `fabric_decoded_rank_<r>_of_<n>.json` beside the capture record | Output path for the decoded JSON (or `.d.ts` with `--emit-ts`). |
| `--replace` | Off | Overwrite an existing decoded file instead of failing. |
| `--emit-ts` | Off | Emit TypeScript declarations for `DecodedFile` and exit. |

Without `--capture`, decode discovers this rank's capture using the same environment variables as manifest generation and capture: rank from `TT_RUN_RANK` (else `OMPI_COMM_WORLD_RANK`, else `0`), world size from `OMPI_COMM_WORLD_SIZE` (else `1`), and logs root from `TT_METAL_LOGS_PATH` (else the working directory).

**Exit codes:**
- `0` — Every router was read in full, every region decoded, and no finding has severity `error`.
- `1` — The decoded file was written, but at least one router, region, or analysis recorded a problem or error finding.
- `2` — Hard failure; no decoded file was written (unreadable inputs, build/manifest mismatch, or refusal to overwrite without `--replace`).

---

## Architecture

`decode_rank` drives the pipeline across five layers, passing plain typed structs across each boundary:

```mermaid
flowchart LR
    inputs[("Manifest + Capture<br/>(.json + .bin)")] --> read["Inputs, Indexing &<br/>Typed Reading"]
    read --> interp["Value Interpretation"]
    read --> analyses["Analyses & Packet Paths"]
    interp --> analyses
    analyses --> file["Decoded File &<br/>Contract Emission"]
    file --> out[("DecodedFile JSON<br/>+ .d.ts via --emit-ts")]
```

| Layer | Responsibility & Key Seams | Details |
| --- | --- | --- |
| **Inputs & Capture Indexing** | `load_decode_inputs` validates the manifest, capture record, `.bin` digest, and cross-file BLAKE3 binding (`DecodeInputs`). `index_rank_capture` pairs manifest routers with capture entries into `RankCapture` / `RouterCapture` with zero-copy spans into the mapped `.bin`. | [docs/READ.md](docs/READ.md) |
| **Typed Region Reading** | `read_region` and `read_ring_buffer` turn raw `.bin` spans into typed `RegionValues<T>` (`RegionReads<T>` rounds-then-full, `InactiveRegion`, or `Unread`) using the manifest's typed wrappers (`L1At<T>`, `StreamReg<T>`, `RingBuffer`). | [docs/READ.md](docs/READ.md) |
| **Value Interpretation** | Translates single typed device values into `DecodedElement` and `DecodedRegion` via `common/`'s serializer, write-only `Serializer<T>` specializations, context-aware `Interpreter<T>` specializations, and stream-register role decoders — checked at compile time across `manifest::RegisteredTypes`. | [docs/INTERPRET.md](docs/INTERPRET.md) |
| **Analyses & Packet Paths** | `decode_router` runs per-router walks and analyses (coverage, activity verdict, 2D VC directions, handshakes, code profiling timers, telemetry statistics, channel slot states when `TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG=1`, and ring-buffer packet path traces via `MeshGeometry`). `decode_rank` then runs rank-wide analyses (`analyze_routing_tables`, `analyze_uncredited_at_peer`) and collects closed-set `Finding`s. | [docs/ANALYSES.md](docs/ANALYSES.md)<br/>[docs/PACKET_PATH.md](docs/PACKET_PATH.md) |
| **Decoded File & Contract Emission** | `make_decoded_file` assembles the single typed `DecodedFile` tree (`header`, `field_categories`, untouched `manifest`, `decoded`). `make_decoded_json` and `emit_decoded_ts` serialize the JSON and emit its `.d.ts` declarations from the exact same struct tree through `common/`'s Wire serializer ([SERIALIZE.md](../common/docs/SERIALIZE.md)). `write_decoded_file` writes atomically via a temporary file. | [docs/ANALYSES.md](docs/ANALYSES.md) |

---

## Output Contract (`DecodedFile`)

A decoded file is a single `DecodedFile` object written directly by `visualizer::write_json` (no ad-hoc JSON patching):

- **`header`** — `decoded_version`, `file_kind`, `manifest_version`, input file digests, capture metadata, decode build identity, and `RankCoverage`.
- **`field_categories`** — `FieldCategory` lookup table per `FieldsOwner` and member name, derived from the manifest's `SourceTable`s.
- **`manifest`** — The rank's untouched static `ManifestFacts`.
- **`decoded`** — Dynamic runtime state (`DecodedRankData`): rank-ordered `findings`, per-chip analyses keyed by chip path, and per-router decoded regions, arch areas, analyses, and packet-path traces keyed by router path.

See [docs/ANALYSES.md](docs/ANALYSES.md) for the dynamic runtime domain model.

---

## Cross-Cutting Policies

- **The model is the index:** Values are read by passing a typed manifest member (`L1At<T>`, `StreamReg<T>`, `RingBuffer`) to `read_region` / `read_ring_buffer`, never by string path or type-name lookup. Paths exist only as keys in the serialized output and findings.
- **Stateless reading:** Reading is a pure function of `RouterCapture` and a manifest member; nothing is cached by path for later stages. Each analysis reads the few regions it needs directly.
- **Only input validation stops decode:** Once `load_decode_inputs` succeeds, runtime hardware or data anomalies never throw — missing bytes become `Unread`, unexpected values are rendered as read, and problems become `Finding`s in `decoded.findings`.
- **Single typed output tree:** All decode results are plain reflectable structs/variants composed under `DecodedFile`, so the emitted JSON and `--emit-ts` TypeScript declarations cannot drift.

---

## Where a Change Goes

| Change | Where |
| --- | --- |
| New router L1 region or stream register | `manifest/` model ([`manifest/docs/MODEL.md`](../manifest/docs/MODEL.md)); decode walks and reads it automatically. |
| New registered device value type | Plain reflectable types work automatically; otherwise add a write-only `Serializer<T>` or context-aware `Interpreter<T>` in `fabric_decode_interpret.hpp` (enforced at compile time). |
| New check on a single router | Router stage (`decode_router`), storing its typed result on `DecodedRouterData`. |
| New check across multiple routers | Rank analysis called from `decode_rank` reading directly from `RankCapture`, with its result attached to `DecodedRankData`. |
| Static manifest invariant | `validate_manifest` in `manifest/` ([`manifest/docs/SERDE_AND_VALIDATION.md`](../manifest/docs/SERDE_AND_VALIDATION.md)), not `decode/`. |
