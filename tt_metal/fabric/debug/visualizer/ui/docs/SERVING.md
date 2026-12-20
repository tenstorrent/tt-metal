# Serving & Loading

Discovers captures on disk or from a browser-picked folder, streams each rank's `fabric_decoded_rank_<r>_of_<n>.json` into memory, and validates cross-rank consistency before handing a `LoadedCapture` to the capture model.

---

## Role & Boundary

```mermaid
flowchart LR
    disk[("Logs / Copy / Run /<br/>Capture Folder")] --> serve["serve.py<br/>(HTTP on 127.0.0.1)"]
    picker["Browser Folder<br/>Pick / Drop"] --> folder["createFolderSource"]
    serve --> served["createServedSource"]
    served --> src["CaptureSource"]
    folder --> src
    src --> loader["loadCapture"]
    loader --> out["LoadedCapture<br/>(or CaptureLoadError)"]
```

- **Server (`serve.py`):** Stdlib Python `ThreadingHTTPServer` bound strictly to `127.0.0.1`. Serves the UI's static files, discovers captures under `--files-path`, and streams decoded JSON files with gzip compression.
- **Data source abstraction (`data_sources.js`):** Hides the difference between `serve.py` (`createServedSource`) and a browser-picked or dropped folder (`createFolderSource`) behind one `CaptureSource` interface (`listCaptures` and `readDecodedText`).
- **Loader (`load_capture.js`):** Reads and parses every rank's decoded JSON for one run, validates header metadata via `describeDecodedFile`, and returns a `LoadedCapture` with per-rank decoded objects, missing rank numbers, and non-fatal warnings.

---

## Server Endpoints & Discovery

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Serves static assets (`html`, `css`, `js`, `svg`, `png`, `ico`) resolved strictly within `ui/`. Defaults `/` to `index.html`. |
| `GET /api/captures` | Rescans the search root and returns JSON (`SourceListing`: root path, `search_stopped_early` flag, and captures grouped into runs and ranks). |
| `GET /files/<path>` | Serves a decoded JSON file by exact lookup in the catalog built from `/api/captures`. Gzip-compresses when the client sends `Accept-Encoding: gzip`, using a bounded mtime/size-keyed in-memory LRU cache (`CaptureCatalog`). |

**Discovery rules (shared across `serve.py` and `data_sources.js`):**
- `serve.py` narrows a logs folder automatically to `generated/fabric_debug/runs` (or `fabric_debug/runs`) when present; otherwise it searches `--files-path` directly.
- Both sources recognize standard run layouts (`runs/<run_id>/captures/<capture_id>/`), copied layouts from `fabric_debug_tool_copy.py` (`<capture_id>/<run_id>/captures/<capture_id>/`), and standalone capture folders containing `fabric_decoded_rank_<r>_of_<n>.json` directly (reported with `run_id: null`).
- Hidden directories (starting with `.`) are skipped. `serve.py` bounds traversal at depth 10 and 20,000 directories and flags `search_stopped_early` when hit.
- Captures sort newest first by `capture_id` (compact UTC timestamp).

---

## Policies & Invariants

- **Strict file allowlist:** `GET /files/<path>` resolves only paths present in the catalog enumerated by `/api/captures`; arbitrary filesystem paths return `404`. Static UI files are verified to resolve under `ui/` with an allowlisted extension.
- **Lock-free compression & bounded cache:** `CaptureCatalog` reads and gzips JSON files outside its catalog lock so concurrent requests on `ThreadingHTTPServer` are not blocked, and caps cached gzipped entries to bound memory.
- **Single-source validation split:** `loadCapture` treats structural or identity mismatches as fatal `CaptureLoadError`s and incomplete rank sets as non-fatal warnings:
  - **Fatal (`CaptureLoadError`):** Mixed `world_size` within a run folder, unreadable file or invalid JSON, `file_kind` other than `"fabric_decoded"`, unsupported `decoded_version` (must match `READABLE_DECODED_VERSION`), missing `capture_id`, filename rank/world-size mismatching `mpi_rank` (0-based) / `world_size`, or ranks disagreeing on `capture_id`.
  - **Non-fatal warning:** Missing ranks (`1..world_size` gaps). The run loads normally and records the gap so chips owned by missing ranks still appear without routers.
- **Responsive progress reporting:** `loadCapture` streams progress bytes while reading and yields an animation frame (with a background-tab timeout fallback) before synchronous `JSON.parse` so the UI updates cleanly on large captures.

---

## Extending This Layer

- **New capture source (e.g., remote archive or object store):** Implement `CaptureSource` (`listCaptures` and `readDecodedText`) in `data_sources.js` and wire it into `app.js` via `showSource`.
- **Supporting a new `decoded_version`:** Update `READABLE_DECODED_VERSION` in `load_capture.js` alongside the corresponding schema handling in `capture_model.js` ([MODEL.md](MODEL.md)).
